import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from functools import partial
import threading
from concurrent.futures import ThreadPoolExecutor

# 尝试导入可选依赖
try:
    import onnx
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    import tensorrt as trt
    TENSORRT_AVAILABLE = True
except ImportError:
    TENSORRT_AVAILABLE = False

try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False


@dataclass
class InferenceConfig:
    """推理配置"""
    # 硬件配置
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True
    use_tensorrt: bool = False
    use_onnx: bool = False
    
    # 推理配置
    batch_size: int = 1
    input_shape: Tuple[int, int, int, int] = (1, 1, 128, 128, 128)  # (B, C, D, H, W)
    
    # 滑动窗口配置
    window_size: Tuple[int, int, int] = (128, 128, 128)
    overlap: Tuple[int, int, int] = (32, 32, 32)
    blend_mode: str = "gaussian"  # gaussian, linear, constant
    
    # 性能优化
    num_workers: int = 4
    pin_memory: bool = True
    enable_cudnn: bool = True
    
    # 模型路径
    model_path: Optional[str] = None
    onnx_path: Optional[str] = None
    tensorrt_path: Optional[str] = None


@dataclass
class InferenceResult:
    """推理结果"""
    segmentation: np.ndarray
    probability_map: np.ndarray
    inference_time_ms: float
    preprocess_time_ms: float
    postprocess_time_ms: float
    total_time_ms: float
    nodules: List[Dict[str, Any]] = field(default_factory=list)


class PerformanceMetrics:
    """性能指标收集器"""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.metrics: Dict[str, List[float]] = {}
        self._lock = threading.Lock()
    
    def record(self, name: str, value: float):
        """记录指标"""
        with self._lock:
            if name not in self.metrics:
                self.metrics[name] = []
            self.metrics[name].append(value)
            
            # 保持窗口大小
            if len(self.metrics[name]) > self.window_size:
                self.metrics[name] = self.metrics[name][-self.window_size:]
    
    def get_stats(self, name: str) -> Dict[str, float]:
        """获取统计信息"""
        with self._lock:
            values = self.metrics.get(name, [])
            if not values:
                return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "count": 0}
            
            arr = np.array(values)
            return {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)),
                "count": len(values),
            }
    
    def get_all_stats(self) -> Dict[str, Dict[str, float]]:
        """获取所有指标统计"""
        return {name: self.get_stats(name) for name in self.metrics}


class ONNXExporter:
    """ONNX模型导出器"""
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self._session: Optional[ort.InferenceSession] = None
    
    def export_model(
        self,
        model: nn.Module,
        output_path: str,
        dummy_input: Optional[torch.Tensor] = None,
        opset_version: int = 17,
        simplify: bool = True
    ) -> bool:
        """
        导出PyTorch模型为ONNX
        
        Args:
            model: PyTorch模型
            output_path: 输出ONNX路径
            dummy_input: 示例输入
            opset_version: ONNX opset版本
            simplify: 是否简化模型
        """
        if not ONNX_AVAILABLE:
            print("ONNX not available, skipping export")
            return False
        
        try:
            model.eval()
            model.to(self.config.device)
            
            # 创建示例输入
            if dummy_input is None:
                dummy_input = torch.randn(
                    *self.config.input_shape,
                    device=self.config.device
                )
            
            # 导出ONNX
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            
            print(f"模型已导出到: {output_path}")
            
            # 验证ONNX模型
            onnx_model = onnx.load(output_path)
            onnx.checker.check_model(onnx_model)
            print("ONNX模型验证通过")
            
            # 简化模型
            if simplify:
                try:
                    import onnxsim
                    onnx_model, check = onnxsim.simplify(onnx_model)
                    if check:
                        onnx.save(onnx_model, output_path)
                        print("ONNX模型已简化")
                    else:
                        print("ONNX模型简化失败，使用原始模型")
                except ImportError:
                    print("onnxsim not available, skipping simplification")
            
            return True
            
        except Exception as e:
            print(f"ONNX导出失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def create_session(
        self,
        onnx_path: str,
        use_gpu: bool = True,
        enable_fp16: bool = True
    ) -> bool:
        """创建ONNX Runtime会话"""
        if not ONNX_AVAILABLE:
            return False
        
        try:
            providers = []
            
            if use_gpu and 'CUDAExecutionProvider' in ort.get_available_providers():
                cuda_provider_options = {
                    'device_id': 0,
                    'arena_extend_strategy': 'kNextPowerOfTwo',
                    'gpu_mem_limit': 2 * 1024 * 1024 * 1024,
                }
                
                if enable_fp16:
                    cuda_provider_options['enable_typed_optimizer'] = True
                
                providers.append(('CUDAExecutionProvider', cuda_provider_options))
            
            # 添加CPU作为备选
            providers.append('CPUExecutionProvider')
            
            # 创建会话选项
            session_options = ort.SessionOptions()
            session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session_options.enable_mem_pattern = True
            session_options.enable_cpu_mem_arena = True
            session_options.intra_op_num_threads = 4
            session_options.inter_op_num_threads = 4
            
            # 创建会话
            self._session = ort.InferenceSession(
                onnx_path,
                sess_options=session_options,
                providers=providers
            )
            
            print(f"ONNX Runtime会话创建成功，使用的Provider: {self._session.get_providers()}")
            return True
            
        except Exception as e:
            print(f"创建ONNX会话失败: {e}")
            return False
    
    def run_inference(self, input_data: np.ndarray) -> np.ndarray:
        """运行ONNX推理"""
        if self._session is None:
            raise RuntimeError("ONNX session not initialized")
        
        inputs = {self._session.get_inputs()[0].name: input_data}
        outputs = self._session.run(None, inputs)
        
        return outputs[0]


class TensorRTConverter:
    """TensorRT模型转换器"""
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self._engine: Optional[Any] = None
        self._context: Optional[Any] = None
        self._trt_logger = trt.Logger(trt.Logger.WARNING) if TENSORRT_AVAILABLE else None
    
    def convert_onnx_to_tensorrt(
        self,
        onnx_path: str,
        output_path: str,
        precision: str = "fp16",
        max_workspace_size: int = 1 << 30  # 1GB
    ) -> bool:
        """
        将ONNX模型转换为TensorRT引擎
        
        Args:
            onnx_path: ONNX模型路径
            output_path: TensorRT引擎输出路径
            precision: 精度模式 (fp32, fp16, int8)
            max_workspace_size: 最大工作空间大小
        """
        if not TENSORRT_AVAILABLE:
            print("TensorRT not available, skipping conversion")
            return False
        
        try:
            with trt.Builder(self._trt_logger) as builder, \
                 builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network, \
                 trt.OnnxParser(network, self._trt_logger) as parser:
                
                # 配置构建器
                config = builder.create_builder_config()
                config.max_workspace_size = max_workspace_size
                
                # 设置精度
                if precision == "fp16" and builder.platform_has_fast_fp16:
                    config.set_flag(trt.BuilderFlag.FP16)
                    print("启用FP16精度")
                elif precision == "int8" and builder.platform_has_fast_int8:
                    config.set_flag(trt.BuilderFlag.INT8)
                    print("启用INT8精度")
                
                # 解析ONNX模型
                with open(onnx_path, 'rb') as f:
                    if not parser.parse(f.read()):
                        print("ONNX解析错误:")
                        for error in range(parser.num_errors):
                            print(parser.get_error(error))
                        return False
                
                # 设置优化配置
                profile = builder.create_optimization_profile()
                input_shape = self.config.input_shape
                
                # 动态批量大小
                min_shape = (1,) + input_shape[1:]
                opt_shape = input_shape
                max_shape = (4,) + input_shape[1:]  # 最大支持batch=4
                
                profile.set_shape(
                    "input",
                    min=min_shape,
                    opt=opt_shape,
                    max=max_shape
                )
                config.add_optimization_profile(profile)
                
                # 构建引擎
                print("正在构建TensorRT引擎...")
                engine = builder.build_serialized_network(network, config)
                
                if engine is None:
                    print("构建TensorRT引擎失败")
                    return False
                
                # 保存引擎
                with open(output_path, 'wb') as f:
                    f.write(engine)
                
                print(f"TensorRT引擎已保存到: {output_path}")
                return True
                
        except Exception as e:
            print(f"TensorRT转换失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def load_engine(self, engine_path: str) -> bool:
        """加载TensorRT引擎"""
        if not TENSORRT_AVAILABLE:
            return False
        
        try:
            runtime = trt.Runtime(self._trt_logger)
            
            with open(engine_path, 'rb') as f:
                self._engine = runtime.deserialize_cuda_engine(f.read())
            
            # 创建执行上下文
            self._context = self._engine.create_execution_context()
            
            print(f"TensorRT引擎加载成功: {engine_path}")
            return True
            
        except Exception as e:
            print(f"加载TensorRT引擎失败: {e}")
            return False


class SlidingWindowInference:
    """滑动窗口推理"""
    
    def __init__(
        self,
        window_size: Tuple[int, int, int] = (128, 128, 128),
        overlap: Tuple[int, int, int] = (32, 32, 32),
        blend_mode: str = "gaussian"
    ):
        self.window_size = window_size
        self.overlap = overlap
        self.blend_mode = blend_mode
        
        # 预计算高斯权重
        self._gaussian_weights = self._create_gaussian_weights(window_size)
    
    def _create_gaussian_weights(self, size: Tuple[int, int, int]) -> np.ndarray:
        """创建高斯权重"""
        d, h, w = size
        sigma = d / 4  # 标准差
        
        # 创建坐标网格
        z = np.linspace(-d/2, d/2, d)
        y = np.linspace(-h/2, h/2, h)
        x = np.linspace(-w/2, w/2, w)
        
        zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
        
        # 计算高斯权重
        weights = np.exp(-(zz**2 + yy**2 + xx**2) / (2 * sigma**2))
        
        # 归一化
        weights = weights / weights.max()
        
        return weights.astype(np.float32)
    
    def _compute_windows(self, image_shape: Tuple[int, int, int]) -> List[Dict]:
        """计算所有滑动窗口"""
        d, h, w = image_shape
        wd, wh, ww = self.window_size
        od, oh, ow = self.overlap
        
        # 步长 = 窗口大小 - 重叠
        sd = wd - od
        sh = wh - oh
        sw = ww - ow
        
        windows = []
        
        # 计算每个维度的窗口起始位置
        z_starts = list(range(0, max(0, d - wd), sd))
        y_starts = list(range(0, max(0, h - wh), sh))
        x_starts = list(range(0, max(0, w - ww), sw))
        
        # 确保覆盖最后一个位置
        if d > wd and (d - wd) not in z_starts:
            z_starts.append(d - wd)
        if h > wh and (h - wh) not in y_starts:
            y_starts.append(h - wh)
        if w > ww and (w - ww) not in x_starts:
            x_starts.append(w - ww)
        
        # 如果图像小于窗口大小
        if d <= wd:
            z_starts = [0]
        if h <= wh:
            y_starts = [0]
        if w <= ww:
            x_starts = [0]
        
        # 生成所有窗口
        for zs in z_starts:
            for ys in y_starts:
                for xs in x_starts:
                    # 计算实际窗口范围
                    ze = min(zs + wd, d)
                    ye = min(ys + wh, h)
                    xe = min(xs + ww, w)
                    
                    # 计算在窗口内的区域
                    window_z_start = 0
                    window_y_start = 0
                    window_x_start = 0
                    
                    window_z_end = ze - zs
                    window_y_end = ye - ys
                    window_x_end = xe - xs
                    
                    windows.append({
                        'image_bounds': (zs, ze, ys, ye, xs, xe),
                        'window_bounds': (
                            window_z_start, window_z_end,
                            window_y_start, window_y_end,
                            window_x_start, window_x_end
                        ),
                        'index': (z_starts.index(zs), y_starts.index(ys), x_starts.index(xs))
                    })
        
        return windows
    
    def run_inference(
        self,
        image: np.ndarray,
        inference_func: Callable[[np.ndarray], np.ndarray],
        batch_size: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        运行滑动窗口推理
        
        Args:
            image: 输入图像 (D, H, W) 或 (C, D, H, W)
            inference_func: 推理函数，输入(B, C, D, H, W)，输出(B, C, D, H, W)
            batch_size: 批量大小
        
        Returns:
            (segmentation, probability_map)
        """
        # 确保图像是4D (C, D, H, W)
        if image.ndim == 3:
            image = np.expand_dims(image, axis=0)
        
        c, d, h, w = image.shape
        wd, wh, ww = self.window_size
        
        # 计算窗口
        windows = self._compute_windows((d, h, w))
        print(f"滑动窗口推理: {len(windows)} 个窗口, 图像大小: ({d}, {h}, {w})")
        
        # 初始化输出和权重累加
        output_shape = (1, 1, d, h, w)  # (B, C, D, H, W)
        output = np.zeros(output_shape, dtype=np.float32)
        weights = np.zeros(output_shape, dtype=np.float32)
        
        # 批量处理窗口
        batch_windows = []
        batch_data = []
        
        for i, window_info in enumerate(windows):
            zs, ze, ys, ye, xs, xe = window_info['image_bounds']
            wzs, wze, wys, wye, wxs, wxe = window_info['window_bounds']
            
            # 提取窗口数据
            window_data = image[:, zs:ze, ys:ye, xs:xe]
            
            # 如果窗口大小不足，进行padding
            if window_data.shape[1:] != (wd, wh, ww):
                pad_d = max(0, wd - window_data.shape[1])
                pad_h = max(0, wh - window_data.shape[2])
                pad_w = max(0, ww - window_data.shape[3])
                
                window_data = np.pad(
                    window_data,
                    ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)),
                    mode='constant',
                    constant_values=-1000  # HU最小值
                )
            
            # 添加到批量
            batch_windows.append(window_info)
            batch_data.append(window_data)
            
            # 当批量满或处理最后一个窗口时
            if len(batch_data) >= batch_size or i == len(windows) - 1:
                # 转换为批量
                batch_tensor = np.stack(batch_data, axis=0)  # (B, C, D, H, W)
                
                # 运行推理
                start_time = time.time()
                batch_output = inference_func(batch_tensor)
                inference_time = time.time() - start_time
                
                # 累加到输出
                for j, win_info in enumerate(batch_windows):
                    zs, ze, ys, ye, xs, xe = win_info['image_bounds']
                    wzs, wze, wys, wye, wxs, wxe = win_info['window_bounds']
                    
                    # 获取该窗口的输出
                    win_output = batch_output[j]  # (C, D, H, W)
                    
                    # 计算权重
                    if self.blend_mode == "gaussian":
                        win_weight = self._gaussian_weights[wzs:wze, wys:wye, wxs:wxe]
                    elif self.blend_mode == "linear":
                        win_weight = np.ones((wze - wzs, wye - wys, wxe - wxs), dtype=np.float32)
                    else:
                        win_weight = np.ones((wze - wzs, wye - wys, wxe - wxs), dtype=np.float32)
                    
                    # 扩展维度以匹配输出
                    win_output = win_output[:, wzs:wze, wys:wye, wxs:wxe]
                    win_weight = np.expand_dims(win_weight, axis=(0, 1))  # (1, 1, D, H, W)
                    
                    # 累加
                    output[:, :, zs:ze, ys:ye, xs:xe] += win_output * win_weight
                    weights[:, :, zs:ze, ys:ye, xs:xe] += win_weight
                
                # 重置批量
                batch_windows = []
                batch_data = []
        
        # 归一化（使用累加的权重）
        output = output / np.maximum(weights, 1e-8)
        
        # 移除批次维度
        probability_map = output[0, 0]  # (D, H, W)
        segmentation = (probability_map > 0.5).astype(np.int32)
        
        return segmentation, probability_map


class OptimizedInferenceEngine:
    """
    优化的推理引擎
    整合所有优化技术：
    - ONNX Runtime 加速
    - TensorRT 优化
    - 混合精度 (AMP)
    - 滑动窗口推理
    - 性能监控
    """
    
    def __init__(
        self,
        model: Optional[nn.Module] = None,
        config: Optional[InferenceConfig] = None
    ):
        self.config = config or InferenceConfig()
        self.model = model
        self._onnx_exporter: Optional[ONNXExporter] = None
        self._trt_converter: Optional[TensorRTConverter] = None
        self._sliding_window: Optional[SlidingWindowInference] = None
        
        self._metrics = PerformanceMetrics()
        self._is_initialized = False
        
        # 推理模式
        self._inference_mode: str = "pytorch"  # pytorch, onnx, tensorrt
        
        # 钩子函数
        self._preprocess_hook: Optional[Callable] = None
        self._postprocess_hook: Optional[Callable] = None
    
    def initialize(self) -> bool:
        """初始化推理引擎"""
        if self._is_initialized:
            return True
        
        # 设置CuDNN
        if self.config.enable_cudnn and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.enabled = True
            print("CuDNN加速已启用")
        
        # 初始化滑动窗口
        self._sliding_window = SlidingWindowInference(
            window_size=self.config.window_size,
            overlap=self.config.overlap,
            blend_mode=self.config.blend_mode
        )
        
        # 初始化ONNX导出器
        if ONNX_AVAILABLE:
            self._onnx_exporter = ONNXExporter(self.config)
        
        # 初始化TensorRT转换器
        if TENSORRT_AVAILABLE:
            self._trt_converter = TensorRTConverter(self.config)
        
        # 移动模型到设备
        if self.model is not None:
            self.model.to(self.config.device)
            self.model.eval()
            
            # 预热
            self._warmup()
        
        self._is_initialized = True
        print(f"推理引擎初始化完成，使用设备: {self.config.device}")
        
        return True
    
    def _warmup(self, iterations: int = 10) -> None:
        """模型预热"""
        if self.model is None:
            return
        
        print(f"模型预热中 ({iterations} 次)...")
        
        # 创建预热输入
        dummy_input = torch.randn(
            *self.config.input_shape,
            device=self.config.device
        )
        
        # 预热
        with torch.no_grad():
            for i in range(iterations):
                start = time.time()
                
                if AMP_AVAILABLE and self.config.use_amp:
                    with autocast():
                        _ = self.model(dummy_input)
                else:
                    _ = self.model(dummy_input)
                
                if i == iterations - 1:
                    elapsed = (time.time() - start) * 1000
                    print(f"预热完成，单次推理时间: {elapsed:.2f}ms")
    
    def convert_to_onnx(
        self,
        output_path: str,
        simplify: bool = True
    ) -> bool:
        """转换模型为ONNX"""
        if self._onnx_exporter is None:
            print("ONNX not available")
            return False
        
        if self.model is None:
            print("模型未加载")
            return False
        
        success = self._onnx_exporter.export_model(
            model=self.model,
            output_path=output_path,
            simplify=simplify
        )
        
        if success:
            self.config.onnx_path = output_path
        
        return success
    
    def load_onnx_session(
        self,
        onnx_path: Optional[str] = None,
        use_gpu: bool = True,
        enable_fp16: bool = True
    ) -> bool:
        """加载ONNX会话"""
        if self._onnx_exporter is None:
            return False
        
        path = onnx_path or self.config.onnx_path
        if path is None:
            print("ONNX路径未指定")
            return False
        
        success = self._onnx_exporter.create_session(path, use_gpu, enable_fp16)
        
        if success:
            self._inference_mode = "onnx"
            self.config.onnx_path = path
        
        return success
    
    def convert_to_tensorrt(
        self,
        onnx_path: Optional[str] = None,
        output_path: str = "model.trt",
        precision: str = "fp16"
    ) -> bool:
        """转换为TensorRT引擎"""
        if self._trt_converter is None:
            print("TensorRT not available")
            return False
        
        path = onnx_path or self.config.onnx_path
        if path is None:
            print("ONNX路径未指定")
            return False
        
        success = self._trt_converter.convert_onnx_to_tensorrt(
            onnx_path=path,
            output_path=output_path,
            precision=precision
        )
        
        if success:
            self.config.tensorrt_path = output_path
        
        return success
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        预处理图像
        
        Args:
            image: 原始CT图像 (D, H, W)，HU值
        
        Returns:
            预处理后的图像 (1, D, H, W)，归一化到[0, 1]
        """
        start_time = time.time()
        
        # 调用预处理钩子
        if self._preprocess_hook:
            image = self._preprocess_hook(image)
        
        # HU值截断
        image = np.clip(image, -1000, 400)
        
        # 归一化到[0, 1]
        image = (image + 1000) / 1400
        
        # 转换为float32
        image = image.astype(np.float32)
        
        # 添加通道维度
        if image.ndim == 3:
            image = np.expand_dims(image, axis=0)  # (1, D, H, W)
        
        elapsed = (time.time() - start_time) * 1000
        self._metrics.record("preprocess_time_ms", elapsed)
        
        return image
    
    def _run_pytorch_inference(self, input_tensor: np.ndarray) -> np.ndarray:
        """运行PyTorch推理"""
        if self.model is None:
            raise RuntimeError("模型未加载")
        
        # 转换为Tensor
        input_torch = torch.from_numpy(input_tensor).to(self.config.device)
        
        # 运行推理
        with torch.no_grad():
            if AMP_AVAILABLE and self.config.use_amp:
                with autocast():
                    output = self.model(input_torch)
            else:
                output = self.model(input_torch)
        
        # 转换为numpy
        if isinstance(output, (list, tuple)):
            output = output[0]
        
        return output.cpu().numpy()
    
    def _run_onnx_inference(self, input_tensor: np.ndarray) -> np.ndarray:
        """运行ONNX推理"""
        if self._onnx_exporter is None:
            raise RuntimeError("ONNX导出器未初始化")
        
        return self._onnx_exporter.run_inference(input_tensor)
    
    def run_inference(
        self,
        image: np.ndarray,
        use_sliding_window: bool = True,
        **kwargs
    ) -> InferenceResult:
        """
        运行完整推理
        
        Args:
            image: 输入CT图像 (D, H, W)，HU值
            use_sliding_window: 是否使用滑动窗口
            **kwargs: 其他参数
        
        Returns:
            InferenceResult: 推理结果
        """
        total_start = time.time()
        
        # 预处理
        preprocessed = self.preprocess(image)
        preprocess_time = (time.time() - total_start) * 1000
        
        # 选择推理函数
        if self._inference_mode == "onnx":
            inference_func = self._run_onnx_inference
        else:
            inference_func = self._run_pytorch_inference
        
        # 运行推理
        inference_start = time.time()
        
        if use_sliding_window and self._sliding_window is not None:
            # 滑动窗口推理
            segmentation, probability_map = self._sliding_window.run_inference(
                image=preprocessed[0],  # 移除批次维度
                inference_func=inference_func,
                batch_size=self.config.batch_size
            )
        else:
            # 直接推理
            input_batch = np.expand_dims(preprocessed, axis=0)  # (1, 1, D, H, W)
            output = inference_func(input_batch)
            probability_map = output[0, 0]
            segmentation = (probability_map > 0.5).astype(np.int32)
        
        inference_time = (time.time() - inference_start) * 1000
        
        # 后处理
        postprocess_start = time.time()
        
        nodules = []
        if self._postprocess_hook:
            nodules = self._postprocess_hook(segmentation, probability_map)
        
        postprocess_time = (time.time() - postprocess_start) * 1000
        total_time = (time.time() - total_start) * 1000
        
        # 记录性能指标
        self._metrics.record("inference_time_ms", inference_time)
        self._metrics.record("total_time_ms", total_time)
        
        return InferenceResult(
            segmentation=segmentation,
            probability_map=probability_map,
            inference_time_ms=inference_time,
            preprocess_time_ms=preprocess_time,
            postprocess_time_ms=postprocess_time,
            total_time_ms=total_time,
            nodules=nodules
        )
    
    def set_preprocess_hook(self, hook: Callable) -> None:
        """设置预处理钩子"""
        self._preprocess_hook = hook
    
    def set_postprocess_hook(self, hook: Callable) -> None:
        """设置后处理钩子"""
        self._postprocess_hook = hook
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计"""
        return {
            'inference_mode': self._inference_mode,
            'device': self.config.device,
            'metrics': self._metrics.get_all_stats(),
        }
    
    def benchmark(
        self,
        image: np.ndarray,
        iterations: int = 50,
        warmup: int = 10
    ) -> Dict[str, Any]:
        """
        性能基准测试
        
        Args:
            image: 测试图像
            iterations: 测试次数
            warmup: 预热次数
        
        Returns:
            性能统计
        """
        print(f"开始性能基准测试: {iterations} 次迭代, {warmup} 次预热")
        
        # 预热
        for i in range(warmup):
            _ = self.run_inference(image, use_sliding_window=False)
        
        # 正式测试
        inference_times = []
        total_times = []
        
        for i in range(iterations):
            result = self.run_inference(image, use_sliding_window=False)
            inference_times.append(result.inference_time_ms)
            total_times.append(result.total_time_ms)
        
        # 统计
        inference_arr = np.array(inference_times)
        total_arr = np.array(total_times)
        
        stats = {
            'iterations': iterations,
            'inference': {
                'mean': float(np.mean(inference_arr)),
                'std': float(np.std(inference_arr)),
                'min': float(np.min(inference_arr)),
                'max': float(np.max(inference_arr)),
                'p95': float(np.percentile(inference_arr, 95)),
                'p99': float(np.percentile(inference_arr, 99)),
            },
            'total': {
                'mean': float(np.mean(total_arr)),
                'std': float(np.std(total_arr)),
                'min': float(np.min(total_arr)),
                'max': float(np.max(total_arr)),
                'p95': float(np.percentile(total_arr, 95)),
                'p99': float(np.percentile(total_arr, 99)),
            },
            'fps': {
                'inference': 1000.0 / float(np.mean(inference_arr)),
                'total': 1000.0 / float(np.mean(total_arr)),
            }
        }
        
        print(f"\n基准测试结果:")
        print(f"  推理时间: {stats['inference']['mean']:.2f} ± {stats['inference']['std']:.2f} ms")
        print(f"  总时间: {stats['total']['mean']:.2f} ± {stats['total']['std']:.2f} ms")
        print(f"  FPS (推理): {stats['fps']['inference']:.2f}")
        print(f"  FPS (总): {stats['fps']['total']:.2f}")
        
        if stats['total']['mean'] < 3000:
            print(f"  ✓ 满足3秒内完成诊断的要求！")
        else:
            print(f"  ✗ 未能满足3秒内完成诊断的要求")
        
        return stats


# 便捷函数
def create_optimized_engine(
    model: nn.Module,
    device: str = None,
    use_amp: bool = True,
    window_size: Tuple[int, int, int] = (128, 128, 128)
) -> OptimizedInferenceEngine:
    """创建优化的推理引擎"""
    config = InferenceConfig(
        device=device or ("cuda" if torch.cuda.is_available() else "cpu"),
        use_amp=use_amp,
        window_size=window_size,
    )
    
    engine = OptimizedInferenceEngine(model=model, config=config)
    engine.initialize()
    
    return engine
