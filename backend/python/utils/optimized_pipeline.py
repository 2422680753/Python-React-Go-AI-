import os
import sys
import time
import threading
import queue
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, Future
from pathlib import Path
import SimpleITK as sitk
import scipy.ndimage as ndi
from functools import partial, lru_cache


# 导入本地模块
try:
    from .chunk_manager import ImageChunkManager, StreamingImageLoader, create_chunk_manager
    from .gpu_accelerator import (
        OptimizedInferenceEngine, InferenceConfig, InferenceResult,
        create_optimized_engine, ONNXExporter, SlidingWindowInference
    )
except ImportError:
    # 直接运行时的导入
    from chunk_manager import ImageChunkManager, StreamingImageLoader, create_chunk_manager
    from gpu_accelerator import (
        OptimizedInferenceEngine, InferenceConfig, InferenceResult,
        create_optimized_engine, ONNXExporter, SlidingWindowInference
    )


@dataclass
class PipelineTiming:
    """流水线各阶段时间统计"""
    total_start: float = 0.0
    total_end: float = 0.0
    
    image_load_start: float = 0.0
    image_load_end: float = 0.0
    
    preprocess_start: float = 0.0
    preprocess_end: float = 0.0
    
    inference_start: float = 0.0
    inference_end: float = 0.0
    
    postprocess_start: float = 0.0
    postprocess_end: float = 0.0
    
    report_start: float = 0.0
    report_end: float = 0.0
    
    def get_metrics(self) -> Dict[str, float]:
        """获取各阶段时间（毫秒）"""
        return {
            'total_ms': (self.total_end - self.total_start) * 1000,
            'image_load_ms': (self.image_load_end - self.image_load_start) * 1000,
            'preprocess_ms': (self.preprocess_end - self.preprocess_start) * 1000,
            'inference_ms': (self.inference_end - self.inference_start) * 1000,
            'postprocess_ms': (self.postprocess_end - self.postprocess_start) * 1000,
            'report_ms': (self.report_end - self.report_start) * 1000,
        }


@dataclass
class DiagnosisPipelineResult:
    """诊断流水线结果"""
    success: bool
    nodules: List[Dict[str, Any]]
    segmentation: np.ndarray
    probability_map: np.ndarray
    timing: Dict[str, float]
    report: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None


class ParallelPreprocessor:
    """
    并行预处理器
    使用多线程/多进程加速预处理
    """
    
    def __init__(
        self,
        num_workers: int = 4,
        use_processes: bool = False
    ):
        self.num_workers = num_workers
        self.use_processes = use_processes
        
        # 预加载常用的重采样参数
        self._resample_cache: Dict[int, np.ndarray] = {}
    
    @staticmethod
    def _normalize_slice(args) -> np.ndarray:
        """归一化单个切片（用于并行处理）"""
        slice_data, window_min, window_max, target_min, target_max = args
        
        # HU值截断
        slice_data = np.clip(slice_data, window_min, window_max)
        
        # 归一化
        normalized = (slice_data - window_min) / (window_max - window_min)
        
        # 缩放到目标范围
        normalized = normalized * (target_max - target_min) + target_min
        
        return normalized.astype(np.float32)
    
    def preprocess_image(
        self,
        image: np.ndarray,
        window_level: float = -600.0,
        window_width: float = 1500.0,
        resample_spacing: Optional[Tuple[float, float, float]] = None
    ) -> np.ndarray:
        """
        预处理整个图像
        
        Args:
            image: 原始CT图像 (D, H, W)
            window_level: 窗位
            window_width: 窗宽
            resample_spacing: 重采样spacing (z, y, x)
        
        Returns:
            预处理后的图像
        """
        start = time.time()
        
        window_min = window_level - window_width / 2
        window_max = window_level + window_width / 2
        
        # 1. HU值截断和归一化（向量化操作，比并行更快）
        image = np.clip(image, window_min, window_max)
        image = (image - window_min) / (window_max - window_min)
        image = image.astype(np.float32)
        
        # 2. 重采样（如果需要）
        if resample_spacing is not None:
            image = self._resample_image(image, resample_spacing)
        
        elapsed = (time.time() - start) * 1000
        # print(f"预处理完成: {elapsed:.2f}ms")
        
        return image
    
    def _resample_image(
        self,
        image: np.ndarray,
        target_spacing: Tuple[float, float, float],
        order: int = 1
    ) -> np.ndarray:
        """重采样图像"""
        original_shape = image.shape
        
        # 计算缩放因子（假设原始spacing为1.0）
        scale_factors = (1.0 / target_spacing[0], 
                         1.0 / target_spacing[1], 
                         1.0 / target_spacing[2])
        
        # 使用scipy进行重采样
        resampled = ndi.zoom(
            image,
            scale_factors,
            order=order,
            mode='nearest'
        )
        
        return resampled


class FastNoduleDetector:
    """
    快速结节检测器
    优化的候选区域提取和假阳性抑制
    """
    
    def __init__(
        self,
        min_volume: int = 10,  # 最小体积（体素数）
        max_volume: int = 10000,
        probability_threshold: float = 0.5
    ):
        self.min_volume = min_volume
        self.max_volume = max_volume
        self.probability_threshold = probability_threshold
        
        # 预计算形态学结构元素
        self._struct_elem = ndi.generate_binary_structure(3, 1)
    
    def detect(
        self,
        segmentation: np.ndarray,
        probability_map: np.ndarray,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> List[Dict[str, Any]]:
        """
        检测结节
        
        Args:
            segmentation: 分割结果 (D, H, W)
            probability_map: 概率图 (D, H, W)
            spacing: 图像spacing (z, y, x)
        
        Returns:
            结节列表
        """
        start = time.time()
        
        # 1. 连通区域分析
        labeled_array, num_features = ndi.label(segmentation, structure=self._struct_elem)
        
        if num_features == 0:
            # print(f"未检测到结节，耗时: {(time.time() - start) * 1000:.2f}ms")
            return []
        
        # 2. 计算连通区域属性
        properties = ndi.measurements.center_of_mass(
            segmentation,
            labeled_array,
            range(1, num_features + 1)
        )
        
        # 计算体积
        volumes = ndi.measurements.sum(
            segmentation.astype(np.int32),
            labeled_array,
            range(1, num_features + 1)
        )
        
        # 3. 过滤和生成结节列表
        nodules = []
        
        for i in range(num_features):
            label = i + 1
            volume = int(volumes[i])
            
            # 体积过滤
            if volume < self.min_volume or volume > self.max_volume:
                continue
            
            # 获取中心
            center = properties[i] if isinstance(properties[i], tuple) else properties[i]
            
            # 提取该区域的概率
            region_mask = (labeled_array == label)
            region_probs = probability_map[region_mask]
            
            if len(region_probs) == 0:
                continue
            
            # 计算平均概率
            avg_probability = float(np.mean(region_probs))
            max_probability = float(np.max(region_probs))
            
            # 概率过滤
            if avg_probability < self.probability_threshold:
                continue
            
            # 计算直径（假设球体）
            # 体积 = (4/3) * π * r^3
            # r = (3V/(4π))^(1/3)
            # diameter = 2r
            physical_volume = volume * np.prod(spacing)  # 物理体积 mm^3
            radius = (3 * physical_volume / (4 * np.pi)) ** (1/3)
            diameter_mm = 2 * radius
            
            # 计算恶性风险评分（简化）
            malignancy_score = self._calculate_malignancy_score(
                diameter_mm, avg_probability, volume
            )
            
            nodule = {
                'id': i + 1,
                'center': {
                    'x': float(center[2]),
                    'y': float(center[1]),
                    'z': float(center[0])
                },
                'diameter_mm': round(diameter_mm, 2),
                'volume_mm3': round(physical_volume, 2),
                'volume_voxels': volume,
                'confidence': round(avg_probability, 4),
                'max_confidence': round(max_probability, 4),
                'malignancy_risk': malignancy_score['risk_level'],
                'malignancy_probability': round(malignancy_score['probability'], 4),
                'features': {
                    'sphericity': self._estimate_sphericity(volume, region_mask),
                    'mean_intensity': float(np.mean(region_probs)),
                }
            }
            
            nodules.append(nodule)
        
        # 按置信度排序
        nodules.sort(key=lambda x: x['confidence'], reverse=True)
        
        elapsed = (time.time() - start) * 1000
        # print(f"结节检测完成: {len(nodules)} 个结节, 耗时: {elapsed:.2f}ms")
        
        return nodules
    
    def _calculate_malignancy_score(
        self,
        diameter_mm: float,
        probability: float,
        volume: int
    ) -> Dict[str, Any]:
        """
        计算恶性风险评分（简化版）
        实际应用中应使用专门的分类器
        """
        # 直径是主要因素
        # <3mm: 极低风险
        # 3-6mm: 低风险
        # 6-8mm: 中风险
        # >8mm: 高风险
        
        if diameter_mm < 3:
            risk_level = 'very_low'
            base_prob = 0.01
        elif diameter_mm < 6:
            risk_level = 'low'
            base_prob = 0.05
        elif diameter_mm < 8:
            risk_level = 'medium'
            base_prob = 0.20
        else:
            risk_level = 'high'
            base_prob = 0.50
        
        # 结合模型置信度
        final_prob = base_prob * 0.6 + probability * 0.4
        
        # 重新确定风险等级
        if final_prob < 0.05:
            risk_level = 'very_low'
        elif final_prob < 0.20:
            risk_level = 'low'
        elif final_prob < 0.50:
            risk_level = 'medium'
        else:
            risk_level = 'high'
        
        return {
            'risk_level': risk_level,
            'probability': final_prob
        }
    
    def _estimate_sphericity(self, volume: int, mask: np.ndarray) -> float:
        """估计球形度"""
        try:
            # 计算凸包体积作为近似
            convex_mask = ndi.binary_dilation(mask, iterations=2)
            convex_volume = np.sum(convex_mask)
            
            if convex_volume == 0:
                return 0.5
            
            # 球形度 = 实际体积 / 凸包体积（简化）
            sphericity = volume / convex_volume
            
            return float(np.clip(sphericity, 0, 1))
        except:
            return 0.5


class AsyncReportGenerator:
    """
    异步报告生成器
    在后台线程生成报告，不阻塞主流程
    """
    
    def __init__(self, num_workers: int = 2):
        self.num_workers = num_workers
        self._executor: Optional[ThreadPoolExecutor] = None
        self._pending_reports: Dict[str, Future] = {}
    
    def start(self) -> None:
        """启动报告生成器"""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.num_workers)
    
    def stop(self) -> None:
        """停止报告生成器"""
        if self._executor:
            self._executor.shutdown(wait=False)
            self._executor = None
    
    def generate_report_async(
        self,
        report_id: str,
        nodules: List[Dict[str, Any]],
        image_info: Dict[str, Any],
        callback: Optional[Callable] = None
    ) -> Future:
        """异步生成报告"""
        if self._executor is None:
            self.start()
        
        future = self._executor.submit(
            self._generate_report_sync,
            report_id, nodules, image_info
        )
        
        if callback:
            future.add_done_callback(
                lambda f: callback(f.result())
            )
        
        self._pending_reports[report_id] = future
        return future
    
    def _generate_report_sync(
        self,
        report_id: str,
        nodules: List[Dict[str, Any]],
        image_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """同步生成报告"""
        start = time.time()
        
        # 统计结节
        total_nodules = len(nodules)
        high_risk = sum(1 for n in nodules if n['malignancy_risk'] == 'high')
        medium_risk = sum(1 for n in nodules if n['malignancy_risk'] == 'medium')
        low_risk = sum(1 for n in nodules if n['malignancy_risk'] in ['low', 'very_low'])
        
        # 找到最大的结节
        if nodules:
            largest_nodule = max(nodules, key=lambda x: x['diameter_mm'])
        else:
            largest_nodule = None
        
        # 生成建议
        recommendations = self._generate_recommendations(nodules)
        
        report = {
            'report_id': report_id,
            'generated_at': time.time(),
            'summary': {
                'total_nodules': total_nodules,
                'high_risk': high_risk,
                'medium_risk': medium_risk,
                'low_risk': low_risk,
            },
            'largest_nodule': largest_nodule,
            'nodules': nodules[:10],  # 只返回前10个
            'recommendations': recommendations,
            'image_info': image_info,
            'generation_time_ms': (time.time() - start) * 1000,
        }
        
        return report
    
    def _generate_recommendations(
        self,
        nodules: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """生成医疗建议"""
        recommendations = []
        
        if not nodules:
            recommendations.append({
                'type': 'normal',
                'title': '未发现异常',
                'content': '本次检查未发现肺结节或其他异常征象。建议定期体检。',
                'priority': 'low'
            })
            return recommendations
        
        # 按风险等级处理
        high_risk = [n for n in nodules if n['malignancy_risk'] == 'high']
        medium_risk = [n for n in nodules if n['malignancy_risk'] == 'medium']
        
        if high_risk:
            recommendations.append({
                'type': 'warning',
                'title': '发现高危结节',
                'content': f'发现 {len(high_risk)} 个高度可疑结节，最大直径 {max(n["diameter_mm"] for n in high_risk):.1f}mm。建议立即进行进一步检查，包括PET-CT或组织活检。',
                'priority': 'high'
            })
        
        if medium_risk:
            recommendations.append({
                'type': 'info',
                'title': '发现中危结节',
                'content': f'发现 {len(medium_risk)} 个中度可疑结节。建议3个月后复查CT，观察结节变化。',
                'priority': 'medium'
            })
        
        # 一般建议
        recommendations.append({
            'type': 'normal',
            'title': '定期随访',
            'content': '建议戒烟，避免有害环境暴露。根据结节情况制定个性化随访计划。',
            'priority': 'low'
        })
        
        return recommendations
    
    def get_report(self, report_id: str, timeout: float = 10.0) -> Optional[Dict[str, Any]]:
        """获取报告"""
        if report_id not in self._pending_reports:
            return None
        
        future = self._pending_reports[report_id]
        
        try:
            result = future.result(timeout=timeout)
            # 移除已完成的报告
            if report_id in self._pending_reports:
                del self._pending_reports[report_id]
            return result
        except:
            return None


class OptimizedDiagnosisPipeline:
    """
    优化的诊断流水线
    目标：3秒内完成从影像加载到诊断结果的完整流程
    
    流程分解（目标时间）：
    1. 影像加载: < 500ms
    2. 预处理: < 300ms
    3. 模型推理: < 1500ms
    4. 后处理: < 200ms
    5. 报告生成: 异步（不阻塞）
    总计: < 2500ms
    """
    
    def __init__(
        self,
        model: Optional[nn.Module] = None,
        config: Optional[InferenceConfig] = None,
        use_async_report: bool = True
    ):
        self.config = config or InferenceConfig()
        self.model = model
        
        # 组件
        self._preprocessor: Optional[ParallelPreprocessor] = None
        self._detector: Optional[FastNoduleDetector] = None
        self._inference_engine: Optional[OptimizedInferenceEngine] = None
        self._report_generator: Optional[AsyncReportGenerator] = None
        self._chunk_manager: Optional[ImageChunkManager] = None
        
        self.use_async_report = use_async_report
        self._is_initialized = False
        
        # 性能统计
        self._timing_history: List[Dict[str, float]] = []
    
    def initialize(self) -> bool:
        """初始化流水线"""
        if self._is_initialized:
            return True
        
        print("初始化诊断流水线...")
        start = time.time()
        
        # 初始化预处理器
        self._preprocessor = ParallelPreprocessor(num_workers=4)
        print("  ✓ 预处理器初始化完成")
        
        # 初始化结节检测器
        self._detector = FastNoduleDetector(
            min_volume=10,
            max_volume=10000,
            probability_threshold=0.3
        )
        print("  ✓ 结节检测器初始化完成")
        
        # 初始化推理引擎
        if self.model is not None:
            self._inference_engine = create_optimized_engine(
                model=self.model,
                device=self.config.device,
                use_amp=self.config.use_amp,
                window_size=self.config.window_size
            )
            print("  ✓ 推理引擎初始化完成")
        
        # 初始化报告生成器
        if self.use_async_report:
            self._report_generator = AsyncReportGenerator(num_workers=2)
            self._report_generator.start()
            print("  ✓ 报告生成器初始化完成")
        
        self._is_initialized = True
        elapsed = (time.time() - start) * 1000
        print(f"诊断流水线初始化完成，耗时: {elapsed:.2f}ms")
        
        return True
    
    def load_image_fast(
        self,
        image_path: str
    ) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        """
        快速加载影像
        使用SimpleITK的优化读取方式
        """
        # 尝试使用分块管理器快速加载
        if self._chunk_manager is None:
            self._chunk_manager = create_chunk_manager(
                chunk_size=(64, 128, 128),
                cache_size_gb=2
            )
        
        # 使用SimpleITK直接加载（对于中等大小的影像）
        try:
            sitk_image = sitk.ReadImage(image_path)
            image = sitk.GetArrayFromImage(sitk_image)
            spacing = sitk_image.GetSpacing()[::-1]  # (z, y, x)
            
            return image.astype(np.int16), tuple(spacing)
            
        except Exception as e:
            print(f"快速加载失败，使用备用方式: {e}")
            # 备用方式
            return self._load_image_fallback(image_path)
    
    def _load_image_fallback(
        self,
        image_path: str
    ) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        """备用加载方式"""
        if os.path.isdir(image_path):
            # DICOM序列
            reader = sitk.ImageSeriesReader()
            dicom_names = reader.GetGDCMSeriesFileNames(image_path)
            reader.SetFileNames(dicom_names)
            sitk_image = reader.Execute()
        else:
            sitk_image = sitk.ReadImage(image_path)
        
        image = sitk.GetArrayFromImage(sitk_image)
        spacing = sitk_image.GetSpacing()[::-1]
        
        return image.astype(np.int16), tuple(spacing)
    
    def run_diagnosis(
        self,
        image: Optional[np.ndarray] = None,
        image_path: Optional[str] = None,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        generate_report: bool = True,
        report_id: Optional[str] = None,
        use_sliding_window: bool = True
    ) -> DiagnosisPipelineResult:
        """
        运行完整诊断
        
        Args:
            image: 输入图像 (D, H, W)
            image_path: 影像路径（如果image为None）
            spacing: 图像spacing
            generate_report: 是否生成报告
            report_id: 报告ID
            use_sliding_window: 是否使用滑动窗口
        
        Returns:
            诊断结果
        """
        if not self._is_initialized:
            self.initialize()
        
        timing = PipelineTiming()
        timing.total_start = time.time()
        
        try:
            # ========== 阶段1: 影像加载 ==========
            if image is None:
                if image_path is None:
                    return DiagnosisPipelineResult(
                        success=False,
                        nodules=[],
                        segmentation=np.array([]),
                        probability_map=np.array([]),
                        timing=timing.get_metrics(),
                        error_message="image和image_path不能同时为None"
                    )
                
                timing.image_load_start = time.time()
                image, spacing = self.load_image_fast(image_path)
                timing.image_load_end = time.time()
            
            image_info = {
                'shape': image.shape,
                'spacing': spacing,
                'dtype': str(image.dtype),
            }
            
            # ========== 阶段2: 预处理 ==========
            timing.preprocess_start = time.time()
            
            preprocessed = self._preprocessor.preprocess_image(
                image=image,
                window_level=-600.0,
                window_width=1500.0
            )
            
            timing.preprocess_end = time.time()
            
            # ========== 阶段3: 模型推理 ==========
            timing.inference_start = time.time()
            
            if self._inference_engine is not None:
                # 使用优化的推理引擎
                result = self._inference_engine.run_inference(
                    image=image,  # 传入原始HU值，引擎内部会预处理
                    use_sliding_window=use_sliding_window
                )
                
                segmentation = result.segmentation
                probability_map = result.probability_map
            else:
                # 没有模型时，生成模拟结果
                print("警告: 没有加载模型，生成模拟结果")
                segmentation = np.zeros_like(preprocessed, dtype=np.int32)
                probability_map = np.zeros_like(preprocessed, dtype=np.float32)
            
            timing.inference_end = time.time()
            
            # ========== 阶段4: 后处理（结节检测） ==========
            timing.postprocess_start = time.time()
            
            nodules = self._detector.detect(
                segmentation=segmentation,
                probability_map=probability_map,
                spacing=spacing
            )
            
            timing.postprocess_end = time.time()
            
            # ========== 阶段5: 报告生成（异步） ==========
            report = None
            if generate_report and self._report_generator:
                timing.report_start = time.time()
                
                actual_report_id = report_id or f"report_{int(time.time())}"
                
                # 异步生成报告
                self._report_generator.generate_report_async(
                    report_id=actual_report_id,
                    nodules=nodules,
                    image_info=image_info
                )
                
                # 快速生成摘要信息（不阻塞）
                report = {
                    'report_id': actual_report_id,
                    'status': 'generating',
                    'summary': {
                        'total_nodules': len(nodules),
                        'high_risk': sum(1 for n in nodules if n['malignancy_risk'] == 'high'),
                        'medium_risk': sum(1 for n in nodules if n['malignancy_risk'] == 'medium'),
                    },
                    'message': '报告正在后台生成，请稍后获取完整报告'
                }
                
                timing.report_end = time.time()
            
            # 完成
            timing.total_end = time.time()
            
            # 记录性能
            metrics = timing.get_metrics()
            self._timing_history.append(metrics)
            
            # 检查是否满足3秒目标
            total_time = metrics['total_ms']
            if total_time > 3000:
                print(f"⚠️  诊断耗时 {total_time:.2f}ms，超过3秒目标")
            else:
                print(f"✓ 诊断完成，耗时 {total_time:.2f}ms，满足3秒目标")
            
            # 打印详细时间分解
            print(f"  影像加载: {metrics['image_load_ms']:.2f}ms")
            print(f"  预处理: {metrics['preprocess_ms']:.2f}ms")
            print(f"  推理: {metrics['inference_ms']:.2f}ms")
            print(f"  后处理: {metrics['postprocess_ms']:.2f}ms")
            if metrics['report_ms'] > 0:
                print(f"  报告生成: {metrics['report_ms']:.2f}ms (异步)")
            
            return DiagnosisPipelineResult(
                success=True,
                nodules=nodules,
                segmentation=segmentation,
                probability_map=probability_map,
                timing=metrics,
                report=report
            )
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            
            timing.total_end = time.time()
            
            return DiagnosisPipelineResult(
                success=False,
                nodules=[],
                segmentation=np.array([]),
                probability_map=np.array([]),
                timing=timing.get_metrics(),
                error_message=str(e)
            )
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """获取性能汇总"""
        if not self._timing_history:
            return {'message': '暂无性能数据'}
        
        metrics_list = list(self._timing_history)
        
        # 提取各阶段时间
        total_times = [m['total_ms'] for m in metrics_list]
        inference_times = [m['inference_ms'] for m in metrics_list]
        
        summary = {
            'total_runs': len(metrics_list),
            'total_time': {
                'mean': float(np.mean(total_times)),
                'std': float(np.std(total_times)),
                'min': float(np.min(total_times)),
                'max': float(np.max(total_times)),
                'p95': float(np.percentile(total_times, 95)),
            },
            'inference_time': {
                'mean': float(np.mean(inference_times)),
                'std': float(np.std(inference_times)),
                'p95': float(np.percentile(inference_times, 95)),
            },
            'meets_3s_target': all(t < 3000 for t in total_times[-10:]) if len(total_times) >= 10 else None,
            'recent_10_avg': float(np.mean(total_times[-10:])) if len(total_times) >= 10 else None,
        }
        
        return summary
    
    def benchmark(
        self,
        image_path: str,
        iterations: int = 10,
        warmup: int = 3
    ) -> Dict[str, Any]:
        """
        基准测试
        
        Args:
            image_path: 测试影像路径
            iterations: 测试次数
            warmup: 预热次数
        
        Returns:
            基准测试结果
        """
        print(f"\n{'='*60}")
        print(f"诊断流水线基准测试")
        print(f"{'='*60}")
        print(f"测试次数: {iterations}, 预热次数: {warmup}")
        print(f"影像路径: {image_path}")
        print()
        
        # 预热
        print(f"预热阶段 ({warmup} 次)...")
        for i in range(warmup):
            _ = self.run_diagnosis(
                image_path=image_path,
                generate_report=False
            )
        
        # 清除历史
        self._timing_history = []
        
        # 正式测试
        print(f"\n正式测试阶段 ({iterations} 次)...")
        for i in range(iterations):
            print(f"  运行 {i+1}/{iterations}...", end='\r')
            result = self.run_diagnosis(
                image_path=image_path,
                generate_report=False
            )
            if not result.success:
                print(f"\n测试失败: {result.error_message}")
                return {'error': result.error_message}
        
        print(f"\n\n{'='*60}")
        print(f"基准测试结果")
        print(f"{'='*60}")
        
        summary = self.get_performance_summary()
        
        print(f"\n总时间统计:")
        print(f"  平均: {summary['total_time']['mean']:.2f} ms")
        print(f"  标准差: {summary['total_time']['std']:.2f} ms")
        print(f"  最小值: {summary['total_time']['min']:.2f} ms")
        print(f"  最大值: {summary['total_time']['max']:.2f} ms")
        print(f"  95%分位: {summary['total_time']['p95']:.2f} ms")
        
        print(f"\n推理时间统计:")
        print(f"  平均: {summary['inference_time']['mean']:.2f} ms")
        print(f"  95%分位: {summary['inference_time']['p95']:.2f} ms")
        
        # 检查是否满足3秒目标
        avg_total = summary['total_time']['mean']
        p95_total = summary['total_time']['p95']
        
        print(f"\n{'='*60}")
        print(f"3秒目标评估")
        print(f"{'='*60}")
        
        if avg_total < 3000:
            print(f"✓ 平均时间 {avg_total:.2f}ms < 3000ms，满足要求")
        else:
            print(f"✗ 平均时间 {avg_total:.2f}ms > 3000ms，需要优化")
        
        if p95_total < 3000:
            print(f"✓ 95%分位时间 {p95_total:.2f}ms < 3000ms，满足要求")
        else:
            print(f"✗ 95%分位时间 {p95_total:.2f}ms > 3000ms，需要优化")
        
        # 计算FPS
        fps_avg = 1000.0 / avg_total
        print(f"\n平均处理速度: {fps_avg:.2f} 病例/秒")
        
        return summary
    
    def shutdown(self) -> None:
        """关闭流水线"""
        if self._report_generator:
            self._report_generator.stop()
        
        if self._chunk_manager:
            self._chunk_manager.close()
        
        self._is_initialized = False
        print("诊断流水线已关闭")


# 便捷函数
def create_optimized_pipeline(
    model: Optional[nn.Module] = None,
    device: str = None,
    use_async_report: bool = True
) -> OptimizedDiagnosisPipeline:
    """创建优化的诊断流水线"""
    config = InferenceConfig(
        device=device or ("cuda" if torch.cuda.is_available() else "cpu"),
        use_amp=True,
        window_size=(128, 128, 128),
    )
    
    pipeline = OptimizedDiagnosisPipeline(
        model=model,
        config=config,
        use_async_report=use_async_report
    )
    
    pipeline.initialize()
    
    return pipeline


# 示例用法
if __name__ == "__main__":
    print("优化诊断流水线示例")
    print("=" * 60)
    
    # 创建模拟数据
    print("\n创建模拟CT数据...")
    np.random.seed(42)
    
    # 模拟CT数据 (128x256x256)
    image_shape = (128, 256, 256)
    image = np.random.normal(-1000, 500, image_shape).astype(np.int16)
    
    # 添加一些模拟结节
    for i in range(3):
        z = np.random.randint(32, 96)
        y = np.random.randint(64, 192)
        x = np.random.randint(64, 192)
        radius = np.random.randint(3, 8)
        
        # 创建球形mask
        zz, yy, xx = np.ogrid[
            max(0, z-radius):min(image_shape[0], z+radius),
            max(0, y-radius):min(image_shape[1], y+radius),
            max(0, x-radius):min(image_shape[2], x+radius)
        ]
        
        dist = np.sqrt((zz - z)**2 + (yy - y)**2 + (xx - x)**2)
        mask = dist <= radius
        
        # 设置结节HU值
        image[
            max(0, z-radius):min(image_shape[0], z+radius),
            max(0, y-radius):min(image_shape[1], y+radius),
            max(0, x-radius):min(image_shape[2], x+radius)
        ][mask] = np.random.randint(0, 100, size=mask.sum())
    
    print(f"模拟数据形状: {image.shape}")
    
    # 创建流水线
    print("\n创建诊断流水线...")
    pipeline = create_optimized_pipeline(model=None, use_async_report=True)
    
    # 运行诊断
    print("\n运行诊断...")
    result = pipeline.run_diagnosis(
        image=image,
        spacing=(1.0, 0.7, 0.7),
        generate_report=True
    )
    
    if result.success:
        print(f"\n诊断成功!")
        print(f"  检测到 {len(result.nodules)} 个结节")
        print(f"  总耗时: {result.timing['total_ms']:.2f}ms")
        
        if result.nodules:
            print(f"\n结节详情:")
            for i, nodule in enumerate(result.nodules[:3]):
                print(f"  结节 {i+1}:")
                print(f"    直径: {nodule['diameter_mm']:.1f}mm")
                print(f"    置信度: {nodule['confidence']:.2%}")
                print(f"    风险等级: {nodule['malignancy_risk']}")
    
    else:
        print(f"\n诊断失败: {result.error_message}")
    
    # 显示性能
    print(f"\n{'='*60}")
    print(f"性能统计")
    print(f"{'='*60}")
    summary = pipeline.get_performance_summary()
    print(f"总耗时: {summary['total_time']['mean']:.2f}ms")
    print(f"推理耗时: {summary['inference_time']['mean']:.2f}ms")
    
    # 清理
    pipeline.shutdown()
