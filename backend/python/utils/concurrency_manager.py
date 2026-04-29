import os
import sys
import time
import signal
import threading
import queue
import multiprocessing
from typing import Dict, List, Tuple, Optional, Any, Callable, TypeVar, Generic
from dataclasses import dataclass, field
from functools import wraps, partial
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, Future, TimeoutError
from pathlib import Path
from contextlib import contextmanager
import asyncio
import logging

# 类型变量
T = TypeVar('T')
R = TypeVar('R')

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==================== 配置类 ====================

@dataclass
class TimeoutConfig:
    """超时配置"""
    # 操作超时时间（秒）
    image_load_timeout: float = 60.0
    inference_timeout: float = 30.0
    preprocess_timeout: float = 10.0
    postprocess_timeout: float = 5.0
    report_timeout: float = 30.0
    
    # 网络超时
    network_timeout: float = 30.0
    download_timeout: float = 300.0
    
    # 大文件配置
    large_file_threshold: int = 500 * 1024 * 1024  # 500MB
    chunk_size: int = 128 * 1024 * 1024  # 128MB
    
    # 重试配置
    max_retries: int = 3
    retry_delay: float = 1.0
    
    # 并发配置
    max_concurrent_tasks: int = 4
    max_queue_size: int = 100


@dataclass
class TaskResult(Generic[R]):
    """任务结果"""
    success: bool
    result: Optional[R] = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    timeout: bool = False
    retries: int = 0


# ==================== 超时装饰器 ====================

class TimeoutException(Exception):
    """超时异常"""
    pass


def timeout(seconds: float, error_message: str = "操作超时"):
    """
    超时装饰器 - 使用线程实现
    
    注意：这是一个软超时，无法终止阻塞的系统调用
    对于真正需要硬超时的操作，使用进程池
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            result = [None]
            exception = [None]
            done = threading.Event()
            
            def target():
                try:
                    result[0] = func(*args, **kwargs)
                except Exception as e:
                    exception[0] = e
                finally:
                    done.set()
            
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            
            # 等待完成或超时
            done.wait(timeout=seconds)
            
            if not done.is_set():
                raise TimeoutException(f"{error_message} (timeout={seconds}s)")
            
            if exception[0] is not None:
                raise exception[0]
            
            return result[0]
        
        return wrapper
    return decorator


# ==================== 进程池超时执行 ====================

class ProcessTimeoutExecutor:
    """
    进程池执行器 - 支持硬超时
    对于可能阻塞的系统调用，使用进程可以真正终止
    """
    
    def __init__(self, max_workers: int = 2):
        self.max_workers = max_workers
        self._pool: Optional[ProcessPoolExecutor] = None
    
    def _ensure_pool(self):
        """确保进程池已创建"""
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=self.max_workers)
    
    def execute(
        self,
        func: Callable[..., T],
        args: Tuple = (),
        kwargs: Dict = None,
        timeout: float = 30.0
    ) -> TaskResult[T]:
        """
        带超时执行函数
        
        Args:
            func: 要执行的函数（必须是可pickle的）
            args: 位置参数
            kwargs: 关键字参数
            timeout: 超时时间（秒）
        
        Returns:
            任务结果
        """
        self._ensure_pool()
        kwargs = kwargs or {}
        start_time = time.time()
        
        try:
            future = self._pool.submit(func, *args, **kwargs)
            result = future.result(timeout=timeout)
            
            return TaskResult(
                success=True,
                result=result,
                execution_time_ms=(time.time() - start_time) * 1000
            )
            
        except TimeoutError:
            return TaskResult(
                success=False,
                error=f"操作超时 (timeout={timeout}s)",
                timeout=True,
                execution_time_ms=(time.time() - start_time) * 1000
            )
            
        except Exception as e:
            return TaskResult(
                success=False,
                error=str(e),
                execution_time_ms=(time.time() - start_time) * 1000
            )
    
    def shutdown(self):
        """关闭进程池"""
        if self._pool:
            self._pool.shutdown(wait=False)
            self._pool = None


# ==================== 重试装饰器 ====================

def retry(
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Tuple = (Exception,),
    on_retry: Optional[Callable[[int, Exception], None]] = None
):
    """
    重试装饰器
    
    Args:
        max_retries: 最大重试次数
        delay: 初始延迟（秒）
        backoff: 退避因子
        exceptions: 需要捕获的异常类型
        on_retry: 重试回调
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            current_delay = delay
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    
                    if attempt == max_retries:
                        break
                    
                    if on_retry:
                        on_retry(attempt + 1, e)
                    
                    logger.warning(
                        f"尝试 {attempt + 1}/{max_retries + 1} 失败: {e}, "
                        f"{current_delay}秒后重试..."
                    )
                    
                    time.sleep(current_delay)
                    current_delay *= backoff
            
            raise last_exception
        
        return wrapper
    return decorator


# ==================== 大文件分块加载器 ====================

@dataclass
class ChunkLoadProgress:
    """分块加载进度"""
    total_chunks: int = 0
    loaded_chunks: int = 0
    total_bytes: int = 0
    loaded_bytes: int = 0
    current_chunk_index: int = 0
    is_complete: bool = False


class ChunkedFileLoader:
    """
    大文件分块加载器
    避免加载大文件时内存不足
    """
    
    def __init__(
        self,
        chunk_size: int = 128 * 1024 * 1024,  # 128MB
        large_file_threshold: int = 500 * 1024 * 1024,  # 500MB
        max_workers: int = 2
    ):
        self.chunk_size = chunk_size
        self.large_file_threshold = large_file_threshold
        self.max_workers = max_workers
        self._progress_callback: Optional[Callable[[ChunkLoadProgress], None]] = None
    
    def set_progress_callback(self, callback: Callable[[ChunkLoadProgress], None]):
        """设置进度回调"""
        self._progress_callback = callback
    
    def is_large_file(self, file_path: str) -> bool:
        """检查是否为大文件"""
        try:
            file_size = os.path.getsize(file_path)
            return file_size >= self.large_file_threshold
        except:
            return False
    
    def get_file_size(self, file_path: str) -> int:
        """获取文件大小"""
        return os.path.getsize(file_path)
    
    def load_file_chunked(
        self,
        file_path: str,
        process_chunk: Optional[Callable[[bytes, int, int], Any]] = None
    ) -> Tuple[bytes, ChunkLoadProgress]:
        """
        分块加载文件
        
        Args:
            file_path: 文件路径
            process_chunk: 可选的块处理函数
        
        Returns:
            (完整数据, 进度信息)
        """
        file_size = self.get_file_size(file_path)
        total_chunks = (file_size + self.chunk_size - 1) // self.chunk_size
        
        progress = ChunkLoadProgress(
            total_chunks=total_chunks,
            total_bytes=file_size
        )
        
        all_data = bytearray()
        
        with open(file_path, 'rb') as f:
            for chunk_index in range(total_chunks):
                # 读取块
                chunk_data = f.read(self.chunk_size)
                if not chunk_data:
                    break
                
                # 处理块
                if process_chunk:
                    process_chunk(chunk_data, chunk_index, total_chunks)
                
                # 累积数据
                all_data.extend(chunk_data)
                
                # 更新进度
                progress.loaded_chunks = chunk_index + 1
                progress.loaded_bytes = len(all_data)
                progress.current_chunk_index = chunk_index
                
                if self._progress_callback:
                    self._progress_callback(progress)
        
        progress.is_complete = True
        
        if self._progress_callback:
            self._progress_callback(progress)
        
        return bytes(all_data), progress


# ==================== 并发任务管理器 ====================

@dataclass
class PrioritizedTask:
    """带优先级的任务"""
    task_id: str
    func: Callable
    args: Tuple = field(default_factory=tuple)
    kwargs: Dict = field(default_factory=dict)
    priority: int = 0  # 越大优先级越高
    timeout: float = 30.0
    callback: Optional[Callable] = None


class ConcurrentTaskManager:
    """
    并发任务管理器
    支持优先级队列、超时、回调
    """
    
    def __init__(
        self,
        max_workers: int = 4,
        max_queue_size: int = 100,
        default_timeout: float = 30.0
    ):
        self.max_workers = max_workers
        self.max_queue_size = max_queue_size
        self.default_timeout = default_timeout
        
        # 任务队列 (使用优先级堆实现)
        self._task_queue: queue.PriorityQueue = queue.PriorityQueue(maxsize=max_queue_size)
        self._results: Dict[str, TaskResult] = {}
        
        # 执行器
        self._executor: Optional[ThreadPoolExecutor] = None
        self._workers: List[threading.Thread] = []
        self._running = False
        self._lock = threading.Lock()
        
        # 任务计数器
        self._task_counter = 0
    
    def start(self):
        """启动任务管理器"""
        if self._running:
            return
        
        self._running = True
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers)
        
        # 启动工作线程
        for _ in range(self.max_workers):
            worker = threading.Thread(target=self._worker_loop, daemon=True)
            worker.start()
            self._workers.append(worker)
        
        logger.info(f"并发任务管理器启动，工作线程数: {self.max_workers}")
    
    def stop(self):
        """停止任务管理器"""
        self._running = False
        
        # 清空队列
        while not self._task_queue.empty():
            try:
                self._task_queue.get_nowait()
            except queue.Empty:
                break
        
        if self._executor:
            self._executor.shutdown(wait=False)
        
        logger.info("并发任务管理器已停止")
    
    def _worker_loop(self):
        """工作线程循环"""
        while self._running:
            try:
                # 从队列获取任务（优先级越高，越早取出）
                # 注意：PriorityQueue是小顶堆，所以存储时取负数
                item = self._task_queue.get(timeout=1.0)
                if item is None:
                    continue
                
                # 解析任务（存储格式: (-priority, task_counter, task)）
                neg_priority, task_counter, task = item
                
                # 执行任务
                self._execute_task(task)
                
                self._task_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"任务执行错误: {e}")
    
    def _execute_task(self, task: PrioritizedTask):
        """执行单个任务"""
        start_time = time.time()
        
        try:
            # 使用超时执行
            @timeout(task.timeout, error_message=f"任务 {task.task_id} 超时")
            def run_func():
                return task.func(*task.args, **task.kwargs)
            
            result = run_func()
            
            task_result = TaskResult(
                success=True,
                result=result,
                execution_time_ms=(time.time() - start_time) * 1000
            )
            
        except TimeoutException as e:
            task_result = TaskResult(
                success=False,
                error=str(e),
                timeout=True,
                execution_time_ms=(time.time() - start_time) * 1000
            )
            
        except Exception as e:
            task_result = TaskResult(
                success=False,
                error=str(e),
                execution_time_ms=(time.time() - start_time) * 1000
            )
        
        # 保存结果
        with self._lock:
            self._results[task.task_id] = task_result
        
        # 执行回调
        if task.callback:
            try:
                task.callback(task_result)
            except Exception as e:
                logger.error(f"回调执行错误: {e}")
    
    def submit(
        self,
        func: Callable[..., T],
        args: Tuple = (),
        kwargs: Dict = None,
        priority: int = 0,
        timeout: float = None,
        callback: Callable[[TaskResult[T]], None] = None,
        task_id: str = None
    ) -> str:
        """
        提交任务
        
        Args:
            func: 要执行的函数
            args: 位置参数
            kwargs: 关键字参数
            priority: 优先级（越大越高）
            timeout: 超时时间
            callback: 完成回调
            task_id: 可选的任务ID
        
        Returns:
            任务ID
        """
        if not self._running:
            self.start()
        
        kwargs = kwargs or {}
        timeout = timeout or self.default_timeout
        
        # 生成任务ID
        with self._lock:
            if task_id is None:
                task_id = f"task_{self._task_counter}"
                self._task_counter += 1
        
        task = PrioritizedTask(
            task_id=task_id,
            func=func,
            args=args,
            kwargs=kwargs,
            priority=priority,
            timeout=timeout,
            callback=callback
        )
        
        # 添加到队列（使用负优先级实现大顶堆）
        try:
            self._task_queue.put((-priority, self._task_counter, task), block=False)
            return task_id
        except queue.Full:
            logger.warning(f"任务队列已满，丢弃任务: {task_id}")
            return ""
    
    def get_result(self, task_id: str, timeout: float = None) -> Optional[TaskResult]:
        """获取任务结果"""
        with self._lock:
            return self._results.get(task_id)
    
    def wait_for_result(
        self,
        task_id: str,
        timeout: float = 60.0,
        poll_interval: float = 0.1
    ) -> Optional[TaskResult]:
        """等待任务完成"""
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            result = self.get_result(task_id)
            if result is not None:
                return result
            time.sleep(poll_interval)
        
        return None
    
    def get_queue_size(self) -> int:
        """获取队列大小"""
        return self._task_queue.qsize()
    
    def get_completed_count(self) -> int:
        """获取已完成任务数"""
        with self._lock:
            return len(self._results)


# ==================== 诊断流水线超时保护 ====================

class TimeoutProtectedPipeline:
    """
    带超时保护的诊断流水线
    确保所有操作都有超时，不会卡死
    """
    
    def __init__(self, config: Optional[TimeoutConfig] = None):
        self.config = config or TimeoutConfig()
        self._process_executor = ProcessTimeoutExecutor(max_workers=2)
        self._task_manager = ConcurrentTaskManager(
            max_workers=self.config.max_concurrent_tasks,
            default_timeout=self.config.inference_timeout
        )
    
    def load_image_with_timeout(
        self,
        image_path: str,
        load_func: Optional[Callable] = None
    ) -> TaskResult:
        """
        带超时加载影像
        
        使用进程池执行，可以真正终止超时的操作
        """
        def load_image_internal(path: str) -> Any:
            # 这里放置实际的加载逻辑
            import SimpleITK as sitk
            sitk_image = sitk.ReadImage(path)
            import numpy as np
            array = sitk.GetArrayFromImage(sitk_image)
            spacing = sitk_image.GetSpacing()[::-1]
            return {
                'array': array,
                'spacing': spacing,
                'shape': array.shape
            }
        
        actual_load_func = load_func or load_image_internal
        
        # 检查是否为大文件
        file_size = 0
        try:
            file_size = os.path.getsize(image_path)
        except:
            pass
        
        if file_size >= self.config.large_file_threshold:
            logger.info(f"大文件检测 ({file_size / 1024 / 1024:.1f}MB)，使用分块加载")
            # 大文件使用分块加载
            return self._load_large_file(image_path)
        
        # 普通文件使用超时保护
        return self._process_executor.execute(
            actual_load_func,
            args=(image_path,),
            timeout=self.config.image_load_timeout
        )
    
    def _load_large_file(self, image_path: str) -> TaskResult:
        """加载大文件"""
        start_time = time.time()
        
        try:
            # 使用分块加载器
            loader = ChunkedFileLoader(
                chunk_size=self.config.chunk_size,
                large_file_threshold=self.config.large_file_threshold
            )
            
            # 这里可以添加进度回调
            data, progress = loader.load_file_chunked(image_path)
            
            # 解析数据
            import SimpleITK as sitk
            import io
            
            # 从内存数据创建图像
            # 注意：这取决于具体的文件格式
            # 这里仅作为示例
            
            return TaskResult(
                success=True,
                result={
                    'data': data,
                    'progress': progress,
                    'is_chunked': True
                },
                execution_time_ms=(time.time() - start_time) * 1000
            )
            
        except Exception as e:
            return TaskResult(
                success=False,
                error=str(e),
                execution_time_ms=(time.time() - start_time) * 1000
            )
    
    def run_inference_with_timeout(
        self,
        inference_func: Callable,
        args: Tuple = (),
        kwargs: Dict = None
    ) -> TaskResult:
        """带超时执行推理"""
        kwargs = kwargs or {}
        
        return self._process_executor.execute(
            inference_func,
            args=args,
            kwargs=kwargs,
            timeout=self.config.inference_timeout
        )
    
    def run_pipeline(
        self,
        image_path: str,
        load_func: Optional[Callable] = None,
        preprocess_func: Optional[Callable] = None,
        inference_func: Optional[Callable] = None,
        postprocess_func: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """
        运行完整诊断流水线，所有阶段都有超时保护
        
        Returns:
            包含各阶段结果的字典
        """
        total_start = time.time()
        results = {
            'success': False,
            'stages': {},
            'total_time_ms': 0,
            'error': None
        }
        
        try:
            # ========== 阶段1: 影像加载 ==========
            logger.info("阶段1: 影像加载")
            load_result = self.load_image_with_timeout(image_path, load_func)
            results['stages']['load'] = {
                'success': load_result.success,
                'time_ms': load_result.execution_time_ms,
                'error': load_result.error
            }
            
            if not load_result.success:
                results['error'] = f"影像加载失败: {load_result.error}"
                return results
            
            image_data = load_result.result
            
            # ========== 阶段2: 预处理 ==========
            if preprocess_func:
                logger.info("阶段2: 预处理")
                preprocess_start = time.time()
                
                @timeout(self.config.preprocess_timeout, "预处理超时")
                def run_preprocess():
                    return preprocess_func(image_data)
                
                try:
                    preprocessed = run_preprocess()
                    results['stages']['preprocess'] = {
                        'success': True,
                        'time_ms': (time.time() - preprocess_start) * 1000
                    }
                    image_data = preprocessed
                except Exception as e:
                    results['stages']['preprocess'] = {
                        'success': False,
                        'time_ms': (time.time() - preprocess_start) * 1000,
                        'error': str(e)
                    }
                    results['error'] = f"预处理失败: {e}"
                    return results
            
            # ========== 阶段3: 推理 ==========
            if inference_func:
                logger.info("阶段3: 模型推理")
                inference_result = self.run_inference_with_timeout(
                    inference_func,
                    args=(image_data,)
                )
                results['stages']['inference'] = {
                    'success': inference_result.success,
                    'time_ms': inference_result.execution_time_ms,
                    'error': inference_result.error
                }
                
                if not inference_result.success:
                    results['error'] = f"推理失败: {inference_result.error}"
                    return results
                
                inference_output = inference_result.result
            else:
                inference_output = None
            
            # ========== 阶段4: 后处理 ==========
            if postprocess_func and inference_output:
                logger.info("阶段4: 后处理")
                postprocess_start = time.time()
                
                @timeout(self.config.postprocess_timeout, "后处理超时")
                def run_postprocess():
                    return postprocess_func(inference_output, image_data)
                
                try:
                    final_result = run_postprocess()
                    results['stages']['postprocess'] = {
                        'success': True,
                        'time_ms': (time.time() - postprocess_start) * 1000
                    }
                    results['final_result'] = final_result
                except Exception as e:
                    results['stages']['postprocess'] = {
                        'success': False,
                        'time_ms': (time.time() - postprocess_start) * 1000,
                        'error': str(e)
                    }
                    results['error'] = f"后处理失败: {e}"
                    return results
            
            # ========== 完成 ==========
            results['success'] = True
            results['total_time_ms'] = (time.time() - total_start) * 1000
            
            # 检查是否满足3秒目标
            if results['total_time_ms'] < 3000:
                logger.info(f"✓ 流水线完成，耗时 {results['total_time_ms']:.2f}ms，满足3秒目标")
            else:
                logger.warning(f"⚠ 流水线完成，耗时 {results['total_time_ms']:.2f}ms，超过3秒目标")
            
            return results
            
        except Exception as e:
            results['error'] = str(e)
            results['total_time_ms'] = (time.time() - total_start) * 1000
            logger.error(f"流水线执行错误: {e}")
            return results
    
    def shutdown(self):
        """关闭所有资源"""
        self._process_executor.shutdown()
        self._task_manager.stop()


# ==================== 便捷函数 ====================

def create_timeout_protected_pipeline(
    image_load_timeout: float = 60.0,
    inference_timeout: float = 30.0,
    large_file_threshold_mb: float = 500.0
) -> TimeoutProtectedPipeline:
    """创建带超时保护的流水线"""
    config = TimeoutConfig(
        image_load_timeout=image_load_timeout,
        inference_timeout=inference_timeout,
        large_file_threshold=int(large_file_threshold_mb * 1024 * 1024)
    )
    
    return TimeoutProtectedPipeline(config)


def run_with_timeout(
    func: Callable[..., T],
    args: Tuple = (),
    kwargs: Dict = None,
    timeout: float = 30.0,
    use_process: bool = False
) -> TaskResult[T]:
    """
    便捷函数：带超时执行函数
    
    Args:
        func: 要执行的函数
        args: 位置参数
        kwargs: 关键字参数
        timeout: 超时时间
        use_process: 是否使用进程（可以真正终止阻塞操作）
    """
    kwargs = kwargs or {}
    
    if use_process:
        executor = ProcessTimeoutExecutor(max_workers=1)
        result = executor.execute(func, args, kwargs, timeout)
        executor.shutdown()
        return result
    else:
        start_time = time.time()
        try:
            @timeout(timeout, "操作超时")
            def run():
                return func(*args, **kwargs)
            
            result = run()
            return TaskResult(
                success=True,
                result=result,
                execution_time_ms=(time.time() - start_time) * 1000
            )
        except TimeoutException as e:
            return TaskResult(
                success=False,
                error=str(e),
                timeout=True,
                execution_time_ms=(time.time() - start_time) * 1000
            )
        except Exception as e:
            return TaskResult(
                success=False,
                error=str(e),
                execution_time_ms=(time.time() - start_time) * 1000
            )


# 示例用法
if __name__ == "__main__":
    print("并发处理和超时保护示例")
    print("=" * 60)
    
    # 示例1: 超时装饰器
    print("\n1. 超时装饰器示例:")
    
    @timeout(2.0, "函数超时")
    def slow_function(wait_time: float) -> str:
        import time
        time.sleep(wait_time)
        return f"完成，等待了 {wait_time} 秒"
    
    # 应该成功
    result1 = run_with_timeout(slow_function, args=(1.0,), timeout=3.0)
    print(f"  等待1秒 (超时3秒): 成功={result1.success}, 结果={result1.result}")
    
    # 应该超时
    result2 = run_with_timeout(slow_function, args=(3.0,), timeout=2.0)
    print(f"  等待3秒 (超时2秒): 成功={result2.success}, 超时={result2.timeout}")
    
    # 示例2: 并发任务管理器
    print("\n2. 并发任务管理器示例:")
    
    manager = ConcurrentTaskManager(max_workers=2, default_timeout=10.0)
    manager.start()
    
    def sample_task(task_id: int, delay: float) -> str:
        import time
        time.sleep(delay)
        return f"任务 {task_id} 完成，等待了 {delay} 秒"
    
    # 提交任务（不同优先级）
    task1 = manager.submit(sample_task, args=(1, 0.5), priority=1)
    task2 = manager.submit(sample_task, args=(2, 0.2), priority=5)  # 更高优先级
    task3 = manager.submit(sample_task, args=(3, 0.1), priority=3)
    
    print(f"  提交了3个任务，队列大小: {manager.get_queue_size()}")
    
    # 等待完成
    import time
    time.sleep(1.0)
    
    print(f"  已完成任务数: {manager.get_completed_count()}")
    
    # 获取结果
    for tid in [task1, task2, task3]:
        result = manager.get_result(tid)
        if result:
            print(f"  任务 {tid}: 成功={result.success}, 结果={result.result}")
    
    manager.stop()
    
    # 示例3: 带超时保护的流水线
    print("\n3. 带超时保护的流水线示例:")
    
    pipeline = create_timeout_protected_pipeline(
        image_load_timeout=30.0,
        inference_timeout=20.0,
        large_file_threshold_mb=500.0
    )
    
    # 模拟各阶段函数
    def mock_load(path: str):
        import numpy as np
        return {
            'array': np.random.randn(128, 256, 256).astype(np.float32),
            'spacing': (1.0, 0.7, 0.7)
        }
    
    def mock_preprocess(data):
        return data
    
    def mock_inference(data):
        import numpy as np
        return {
            'segmentation': np.random.randint(0, 2, (128, 256, 256)),
            'probability': np.random.random((128, 256, 256)).astype(np.float32)
        }
    
    def mock_postprocess(output, image):
        return {
            'nodules': [
                {'id': 1, 'confidence': 0.95, 'diameter': 8.5},
                {'id': 2, 'confidence': 0.75, 'diameter': 4.2}
            ]
        }
    
    # 运行流水线
    result = pipeline.run_pipeline(
        image_path="mock_image.nii",
        load_func=mock_load,
        preprocess_func=mock_preprocess,
        inference_func=mock_inference,
        postprocess_func=mock_postprocess
    )
    
    print(f"  流水线执行结果:")
    print(f"    成功: {result['success']}")
    print(f"    总耗时: {result['total_time_ms']:.2f}ms")
    
    for stage, info in result['stages'].items():
        print(f"    {stage}: 成功={info['success']}, 耗时={info['time_ms']:.2f}ms")
    
    if result.get('final_result'):
        print(f"    检测到 {len(result['final_result']['nodules'])} 个结节")
    
    pipeline.shutdown()
    
    print("\n" + "=" * 60)
    print("示例完成")
