import os
import numpy as np
import torch
import threading
import queue
import time
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, Future
import SimpleITK as sitk
import scipy.ndimage as ndi
from functools import lru_cache


@dataclass
class ImageChunk:
    """影像分块数据类"""
    chunk_id: str
    start_indices: Tuple[int, int, int]  # (z, y, x)
    end_indices: Tuple[int, int, int]
    data: Optional[np.ndarray] = None
    is_loaded: bool = False
    is_processed: bool = False
    priority: int = 0
    load_time: float = 0.0
    access_count: int = 0


@dataclass
class ChunkRequest:
    """分块加载请求"""
    chunk_id: str
    priority: int = 0
    callback: Optional[Callable] = None
    requested_at: float = field(default_factory=time.time)


class ChunkCacheManager:
    """
    分块缓存管理器
    使用LRU策略管理缓存
    """
    
    def __init__(
        self,
        max_cache_size_bytes: int = 4 * 1024 * 1024 * 1024,  # 4GB
        max_chunks: int = 100,
        chunk_size: Tuple[int, int, int] = (128, 128, 128)
    ):
        self.max_cache_size_bytes = max_cache_size_bytes
        self.max_chunks = max_chunks
        self.chunk_size = chunk_size
        
        self.cache: Dict[str, ImageChunk] = {}
        self.access_order: List[str] = []
        self._lock = threading.RLock()
        
        # 统计信息
        self.hits = 0
        self.misses = 0
        self.evictions = 0
    
    def get(self, chunk_id: str) -> Optional[ImageChunk]:
        """获取缓存的分块"""
        with self._lock:
            if chunk_id in self.cache:
                chunk = self.cache[chunk_id]
                chunk.access_count += 1
                
                # 更新访问顺序
                if chunk_id in self.access_order:
                    self.access_order.remove(chunk_id)
                self.access_order.append(chunk_id)
                
                self.hits += 1
                return chunk
            
            self.misses += 1
            return None
    
    def put(self, chunk: ImageChunk) -> None:
        """添加分块到缓存"""
        with self._lock:
            # 检查是否需要淘汰
            while self._needs_eviction(chunk):
                self._evict()
            
            # 添加到缓存
            self.cache[chunk.chunk_id] = chunk
            
            # 更新访问顺序
            if chunk.chunk_id in self.access_order:
                self.access_order.remove(chunk.chunk_id)
            self.access_order.append(chunk.chunk_id)
    
    def _needs_eviction(self, new_chunk: ImageChunk) -> bool:
        """检查是否需要淘汰"""
        # 检查数量限制
        if len(self.cache) >= self.max_chunks:
            return True
        
        # 检查大小限制
        current_size = self._get_current_size_bytes()
        chunk_size = self._estimate_chunk_size(new_chunk)
        
        return (current_size + chunk_size) > self.max_cache_size_bytes
    
    def _evict(self) -> None:
        """淘汰最久未使用的分块"""
        if not self.access_order:
            return
        
        chunk_id = self.access_order.pop(0)
        
        if chunk_id in self.cache:
            del self.cache[chunk_id]
            self.evictions += 1
    
    def _get_current_size_bytes(self) -> int:
        """获取当前缓存大小"""
        total = 0
        for chunk in self.cache.values():
            if chunk.data is not None:
                total += chunk.data.nbytes
        return total
    
    def _estimate_chunk_size(self, chunk: ImageChunk) -> int:
        """估算分块大小"""
        if chunk.data is not None:
            return chunk.data.nbytes
        
        # 估算：假设16位整数
        return int(np.prod(self.chunk_size) * 2)
    
    def clear(self) -> None:
        """清空缓存"""
        with self._lock:
            self.cache.clear()
            self.access_order.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._lock:
            total = self.hits + self.misses
            hit_rate = self.hits / total if total > 0 else 0.0
            
            return {
                'cache_size': len(self.cache),
                'max_chunks': self.max_chunks,
                'hits': self.hits,
                'misses': self.misses,
                'evictions': self.evictions,
                'hit_rate': hit_rate,
                'current_size_bytes': self._get_current_size_bytes(),
                'max_cache_size_bytes': self.max_cache_size_bytes,
            }


class AsyncChunkLoader:
    """
    异步分块加载器
    使用后台线程池加载分块
    """
    
    def __init__(
        self,
        cache_manager: ChunkCacheManager,
        num_workers: int = 4,
        max_queue_size: int = 50
    ):
        self.cache_manager = cache_manager
        self.num_workers = num_workers
        self.max_queue_size = max_queue_size
        
        self.request_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self.executor: Optional[ThreadPoolExecutor] = None
        self._running = False
        self._workers: List[threading.Thread] = []
        
        # 加载函数
        self.load_chunk_func: Optional[Callable] = None
    
    def start(self) -> None:
        """启动加载器"""
        if self._running:
            return
        
        self._running = True
        self.executor = ThreadPoolExecutor(max_workers=self.num_workers)
        
        # 启动工作线程
        for _ in range(self.num_workers):
            worker = threading.Thread(target=self._worker_loop, daemon=True)
            worker.start()
            self._workers.append(worker)
    
    def stop(self) -> None:
        """停止加载器"""
        self._running = False
        
        # 清空队列
        while not self.request_queue.empty():
            try:
                self.request_queue.get_nowait()
            except queue.Empty:
                break
        
        if self.executor:
            self.executor.shutdown(wait=False)
    
    def _worker_loop(self) -> None:
        """工作线程循环"""
        while self._running:
            try:
                request = self.request_queue.get(timeout=0.1)
                
                if self.load_chunk_func:
                    # 执行加载
                    chunk = self.load_chunk_func(request.chunk_id)
                    
                    if chunk:
                        # 添加到缓存
                        self.cache_manager.put(chunk)
                        
                        # 执行回调
                        if request.callback:
                            request.callback(chunk)
                
                self.request_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"加载分块时出错: {e}")
    
    def request_chunk(
        self,
        chunk_id: str,
        priority: int = 0,
        callback: Optional[Callable] = None
    ) -> bool:
        """
        请求加载分块
        
        Returns:
            bool: 如果已在缓存中返回True，否则返回False（需要异步加载）
        """
        # 检查缓存
        cached = self.cache_manager.get(chunk_id)
        if cached is not None:
            if callback:
                callback(cached)
            return True
        
        # 提交到加载队列
        try:
            request = ChunkRequest(
                chunk_id=chunk_id,
                priority=priority,
                callback=callback
            )
            self.request_queue.put_nowait(request)
            return False
        except queue.Full:
            # 队列满，忽略低优先级请求
            return False
    
    def preload_chunks(
        self,
        chunk_ids: List[str],
        priority: int = 0
    ) -> None:
        """预加载多个分块"""
        for chunk_id in chunk_ids:
            self.request_chunk(chunk_id, priority)
    
    def set_load_function(self, func: Callable) -> None:
        """设置加载函数"""
        self.load_chunk_func = func


class ImageChunkManager:
    """
    影像分块管理器
    负责将大影像分块处理，支持千张切片流畅滚动
    """
    
    def __init__(
        self,
        chunk_size: Tuple[int, int, int] = (128, 128, 128),
        overlap: Tuple[int, int, int] = (16, 16, 16),
        cache_size_bytes: int = 4 * 1024 * 1024 * 1024,
        num_workers: int = 4
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        
        # 影像信息
        self.image_path: Optional[str] = None
        self.image: Optional[np.ndarray] = None
        self.image_shape: Tuple[int, int, int] = (0, 0, 0)
        self.spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
        
        # 分块信息
        self.chunk_grid: Tuple[int, int, int] = (0, 0, 0)
        self.chunk_info: Dict[str, Dict[str, Any]] = {}
        
        # 缓存和异步加载
        self.cache_manager = ChunkCacheManager(
            max_cache_size_bytes=cache_size_bytes,
            chunk_size=chunk_size
        )
        self.async_loader = AsyncChunkLoader(
            cache_manager=self.cache_manager,
            num_workers=num_workers
        )
        
        # 预加载配置
        self.preload_ahead: int = 10  # 预加载前方切片数
        self.preload_behind: int = 5   # 预加载后方切片数
        
        self._initialized = False
    
    def load_image(
        self,
        image_path: str,
        use_memory_mapping: bool = True
    ) -> bool:
        """
        加载影像
        
        Args:
            image_path: 影像路径
            use_memory_mapping: 是否使用内存映射（适用于大影像）
        """
        try:
            # 读取影像
            if image_path.endswith('.dcm') or os.path.isdir(image_path):
                # DICOM格式
                image, spacing = self._load_dicom(image_path)
            else:
                # NIfTI等格式
                sitk_image = sitk.ReadImage(image_path)
                image = sitk.GetArrayFromImage(sitk_image)
                spacing = sitk_image.GetSpacing()[::-1]  # 转换为(z, y, x)
            
            self.image = image.astype(np.float32)
            self.image_shape = image.shape
            self.spacing = tuple(spacing)
            self.image_path = image_path
            
            # 计算分块网格
            self._calculate_chunks()
            
            # 设置异步加载函数
            self.async_loader.set_load_function(self._load_chunk_by_id)
            self.async_loader.start()
            
            self._initialized = True
            
            print(f"影像加载成功: {self.image_shape}, spacing: {self.spacing}")
            print(f"分块网格: {self.chunk_grid}, 总分块数: {len(self.chunk_info)}")
            
            return True
            
        except Exception as e:
            print(f"加载影像失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _load_dicom(self, path: str) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        """加载DICOM影像"""
        if os.path.isdir(path):
            # DICOM序列
            reader = sitk.ImageSeriesReader()
            dicom_names = reader.GetGDCMSeriesFileNames(path)
            reader.SetFileNames(dicom_names)
            image = reader.Execute()
        else:
            # 单个DICOM文件
            image = sitk.ReadImage(path)
        
        array = sitk.GetArrayFromImage(image)
        spacing = image.GetSpacing()[::-1]  # (z, y, x)
        
        return array, spacing
    
    def _calculate_chunks(self) -> None:
        """计算分块网格"""
        d, h, w = self.image_shape
        cd, ch, cw = self.chunk_size
        od, oh, ow = self.overlap
        
        # 有效步长 = 块大小 - 重叠
        sd = cd - od
        sh = ch - oh
        sw = cw - ow
        
        # 计算需要的块数（向上取整）
        nd = max(1, int(np.ceil((d - cd) / sd)) + 1 if d > cd else 1)
        nh = max(1, int(np.ceil((h - ch) / sh)) + 1 if h > ch else 1)
        nw = max(1, int(np.ceil((w - cw) / sw)) + 1 if w > cw else 1)
        
        self.chunk_grid = (nd, nh, nw)
        
        # 计算每个块的位置
        self.chunk_info = {}
        
        for zd in range(nd):
            for yh in range(nh):
                for xw in range(nw):
                    # 计算起始位置
                    z_start = min(zd * sd, d - cd) if d > cd else 0
                    y_start = min(yh * sh, h - ch) if h > ch else 0
                    x_start = min(xw * sw, w - cw) if w > cw else 0
                    
                    # 计算结束位置
                    z_end = min(z_start + cd, d)
                    y_end = min(y_start + ch, h)
                    x_end = min(x_start + cw, w)
                    
                    chunk_id = f"chunk_{zd}_{yh}_{xw}"
                    
                    self.chunk_info[chunk_id] = {
                        'indices': (zd, yh, xw),
                        'start': (z_start, y_start, x_start),
                        'end': (z_end, y_end, x_end),
                        'slice_range': (z_start, z_end),
                    }
    
    def _load_chunk_by_id(self, chunk_id: str) -> Optional[ImageChunk]:
        """根据ID加载分块"""
        if chunk_id not in self.chunk_info:
            return None
        
        info = self.chunk_info[chunk_id]
        z_start, y_start, x_start = info['start']
        z_end, y_end, x_end = info['end']
        
        # 从影像中提取分块
        chunk_data = self.image[z_start:z_end, y_start:y_end, x_start:x_end].copy()
        
        # 预处理（归一化等）
        chunk_data = self._preprocess_chunk(chunk_data)
        
        chunk = ImageChunk(
            chunk_id=chunk_id,
            start_indices=(z_start, y_start, x_start),
            end_indices=(z_end, y_end, x_end),
            data=chunk_data,
            is_loaded=True,
            is_processed=True,
            load_time=time.time()
        )
        
        return chunk
    
    def _preprocess_chunk(self, data: np.ndarray) -> np.ndarray:
        """预处理分块"""
        # HU值截断和归一化
        data = np.clip(data, -1000, 400)
        data = (data + 1000) / 1400
        
        return data.astype(np.float32)
    
    def get_slice(
        self,
        slice_index: int,
        async_callback: Optional[Callable] = None
    ) -> Optional[np.ndarray]:
        """
        获取指定切片
        
        Args:
            slice_index: 切片索引（z轴）
            async_callback: 异步加载回调（如果数据不在缓存中）
        
        Returns:
            切片数据，如果不在缓存中且需要异步加载则返回None
        """
        if not self._initialized:
            return None
        
        d, h, w = self.image_shape
        
        if slice_index < 0 or slice_index >= d:
            return None
        
        # 找到包含该切片的所有分块
        relevant_chunks = []
        for chunk_id, info in self.chunk_info.items():
            z_start, z_end = info['slice_range']
            if z_start <= slice_index < z_end:
                relevant_chunks.append((chunk_id, info))
        
        if not relevant_chunks:
            return None
        
        # 检查缓存
        all_cached = True
        for chunk_id, _ in relevant_chunks:
            if self.cache_manager.get(chunk_id) is None:
                all_cached = False
                
                # 请求异步加载
                self.async_loader.request_chunk(chunk_id, priority=10, callback=async_callback)
        
        if not all_cached:
            # 触发预加载邻近切片
            self._trigger_preload(slice_index)
            return None
        
        # 从缓存中提取切片
        slices = []
        for chunk_id, info in relevant_chunks:
            chunk = self.cache_manager.get(chunk_id)
            if chunk is not None and chunk.data is not None:
                z_start, _, _ = info['start']
                local_slice = slice_index - z_start
                
                if 0 <= local_slice < chunk.data.shape[0]:
                    slices.append((info['start'], chunk.data[local_slice]))
        
        if not slices:
            return None
        
        # 合成分片（处理重叠区域）
        # 简化：假设没有重叠或取第一个
        return slices[0][1] if slices else None
    
    def _trigger_preload(self, current_slice: int) -> None:
        """触发预加载邻近切片"""
        d, _, _ = self.image_shape
        
        # 计算需要预加载的切片范围
        preload_slices = []
        for offset in range(-self.preload_behind, self.preload_ahead + 1):
            s = current_slice + offset
            if 0 <= s < d:
                preload_slices.append(s)
        
        # 找到这些切片对应的分块
        chunks_to_preload = set()
        for s in preload_slices:
            for chunk_id, info in self.chunk_info.items():
                z_start, z_end = info['slice_range']
                if z_start <= s < z_end:
                    chunks_to_preload.add(chunk_id)
        
        # 预加载这些分块
        self.async_loader.preload_chunks(list(chunks_to_preload), priority=5)
    
    def get_chunk_for_inference(
        self,
        center: Tuple[int, int, int],
        size: Tuple[int, int, int]
    ) -> Optional[np.ndarray]:
        """
        获取推理用的分块
        
        Args:
            center: 中心坐标 (z, y, x)
            size: 分块大小 (d, h, w)
        
        Returns:
            分块数据
        """
        if not self._initialized or self.image is None:
            return None
        
        d, h, w = self.image_shape
        cd, ch, cw = size
        cz, cy, cx = center
        
        # 计算边界
        z_start = max(0, min(cz - cd // 2, d - cd))
        y_start = max(0, min(cy - ch // 2, h - ch))
        x_start = max(0, min(cx - cw // 2, w - cw))
        
        z_end = min(z_start + cd, d)
        y_end = min(y_start + ch, h)
        x_end = min(x_start + cw, w)
        
        # 提取分块
        chunk = self.image[z_start:z_end, y_start:y_end, x_start:x_end].copy()
        
        # 预处理
        chunk = self._preprocess_chunk(chunk)
        
        # 如果需要padding
        if chunk.shape != size:
            pad_d = size[0] - chunk.shape[0]
            pad_h = size[1] - chunk.shape[1]
            pad_w = size[2] - chunk.shape[2]
            
            chunk = np.pad(
                chunk,
                ((0, pad_d), (0, pad_h), (0, pad_w)),
                mode='constant',
                constant_values=0
            )
        
        return chunk
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'initialized': self._initialized,
            'image_shape': self.image_shape,
            'spacing': self.spacing,
            'chunk_grid': self.chunk_grid,
            'total_chunks': len(self.chunk_info),
            'cache_stats': self.cache_manager.get_stats(),
        }
    
    def close(self) -> None:
        """关闭管理器"""
        self.async_loader.stop()
        self.cache_manager.clear()
        self.image = None
        self._initialized = False


class StreamingImageLoader:
    """
    流式影像加载器
    支持超大影像的流式加载，适用于千张以上切片
    """
    
    def __init__(
        self,
        chunk_manager: ImageChunkManager,
        prefetch_window: int = 20
    ):
        self.chunk_manager = chunk_manager
        self.prefetch_window = prefetch_window
        
        self.current_slice: int = 0
        self.total_slices: int = 0
        self.on_slice_loaded: Optional[Callable] = None
        
        # 滚动缓冲区
        self.buffer: Dict[int, np.ndarray] = {}
        self.buffer_size: int = 50
    
    def initialize(self, image_path: str) -> bool:
        """初始化加载器"""
        success = self.chunk_manager.load_image(image_path)
        
        if success:
            stats = self.chunk_manager.get_stats()
            self.total_slices = stats['image_shape'][0]
            
            # 预加载初始窗口
            self._prefetch_window(0)
        
        return success
    
    def set_current_slice(self, index: int) -> Optional[np.ndarray]:
        """设置当前切片"""
        if index < 0 or index >= self.total_slices:
            return None
        
        self.current_slice = index
        
        # 检查缓冲区
        if index in self.buffer:
            # 触发预加载下一个窗口
            self._prefetch_window(index)
            return self.buffer[index]
        
        # 尝试获取切片
        def callback(chunk):
            if self.on_slice_loaded:
                self.on_slice_loaded()
        
        slice_data = self.chunk_manager.get_slice(index, async_callback=callback)
        
        if slice_data is not None:
            # 添加到缓冲区
            self._add_to_buffer(index, slice_data)
        
        return slice_data
    
    def _add_to_buffer(self, index: int, data: np.ndarray) -> None:
        """添加到缓冲区"""
        self.buffer[index] = data
        
        # 限制缓冲区大小
        if len(self.buffer) > self.buffer_size:
            # 移除最旧的
            sorted_indices = sorted(self.buffer.keys())
            for idx in sorted_indices[:-self.buffer_size]:
                del self.buffer[idx]
    
    def _prefetch_window(self, center: int) -> None:
        """预加载窗口内的切片"""
        start = max(0, center - self.prefetch_window // 2)
        end = min(self.total_slices, center + self.prefetch_window // 2)
        
        # 对于不在缓冲区的切片，触发预加载
        for idx in range(start, end):
            if idx not in self.buffer:
                # 异步请求
                self.chunk_manager.get_slice(idx)
    
    def scroll_to(self, target_index: int, direction: int = 0) -> List[Tuple[int, Optional[np.ndarray]]]:
        """
        滚动到目标索引
        
        Args:
            target_index: 目标索引
            direction: 滚动方向 (-1: 向上, 0: 任意, 1: 向下)
        
        Returns:
            范围内的切片数据列表
        """
        results = []
        
        # 确定滚动范围
        if direction == 0:
            # 直接跳转到目标
            step = 1
            start = min(self.current_slice, target_index)
            end = max(self.current_slice, target_index) + 1
        else:
            # 连续滚动
            step = direction
            start = self.current_slice
            end = target_index + step
        
        # 遍历获取切片
        for idx in range(start, end, step):
            data = self.set_current_slice(idx)
            results.append((idx, data))
        
        self.current_slice = target_index
        
        return results
    
    def get_visible_slices(
        self,
        viewport_height: int,
        slice_height: int = 1
    ) -> List[Tuple[int, Optional[np.ndarray]]]:
        """获取可见范围内的切片"""
        visible_count = max(1, viewport_height // slice_height)
        
        start = max(0, self.current_slice - visible_count // 2)
        end = min(self.total_slices, start + visible_count)
        
        results = []
        for idx in range(start, end):
            data = self.set_current_slice(idx)
            results.append((idx, data))
        
        return results
    
    def get_buffer_stats(self) -> Dict[str, Any]:
        """获取缓冲区统计"""
        return {
            'current_slice': self.current_slice,
            'total_slices': self.total_slices,
            'buffer_size': len(self.buffer),
            'buffer_max_size': self.buffer_size,
            'chunk_stats': self.chunk_manager.get_stats(),
        }


# 便捷函数
def create_chunk_manager(
    chunk_size: Tuple[int, int, int] = (128, 128, 128),
    cache_size_gb: int = 4
) -> ImageChunkManager:
    """创建分块管理器"""
    return ImageChunkManager(
        chunk_size=chunk_size,
        cache_size_bytes=cache_size_gb * 1024 * 1024 * 1024
    )


def create_streaming_loader(
    image_path: str,
    chunk_size: Tuple[int, int, int] = (128, 128, 128)
) -> Optional[StreamingImageLoader]:
    """创建流式加载器"""
    chunk_manager = create_chunk_manager(chunk_size=chunk_size)
    loader = StreamingImageLoader(chunk_manager)
    
    if loader.initialize(image_path):
        return loader
    
    return None
