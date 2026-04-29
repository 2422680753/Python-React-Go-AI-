import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects, binary_dilation, disk, ball
from skimage.filters import gaussian
import scipy.ndimage as ndi
import math


@dataclass
class CandidateRegion:
    """候选区域数据类"""
    region_id: int
    center: Tuple[float, float, float]  # (z, y, x)
    bbox: Tuple[int, int, int, int, int, int]  # (z_min, z_max, y_min, y_max, x_min, x_max)
    volume: float
    diameter: float
    max_confidence: float
    mean_confidence: float
    features: Dict[str, float] = None
    is_true_positive: Optional[bool] = None
    false_positive_score: Optional[float] = None


class FeatureExtractor3D:
    """
    3D候选区域特征提取器
    用于假阳性抑制分类器
    """
    
    def __init__(self, spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)):
        self.spacing = spacing
    
    def extract_all_features(
        self, 
        region, 
        probability_map: np.ndarray,
        original_image: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        提取所有特征
        """
        features = {}
        
        # 几何特征
        features.update(self._extract_geometric_features(region))
        
        # 强度特征
        features.update(self._extract_intensity_features(region, probability_map))
        
        # 形状特征
        features.update(self._extract_shape_features(region))
        
        # 上下文特征
        features.update(self._extract_context_features(region, probability_map))
        
        # 纹理特征（如果有原始图像）
        if original_image is not None:
            features.update(self._extract_texture_features(region, original_image))
        
        return features
    
    def _extract_geometric_features(self, region) -> Dict[str, float]:
        """几何特征"""
        features = {}
        
        # 体积
        volume = region.area * np.prod(self.spacing)
        features['volume'] = volume
        
        # 等效球直径
        diameter = (6 * volume / np.pi) ** (1/3)
        features['diameter'] = diameter
        
        # 质心坐标
        centroid = region.centroid
        features['centroid_z'] = centroid[0] * self.spacing[0]
        features['centroid_y'] = centroid[1] * self.spacing[1]
        features['centroid_x'] = centroid[2] * self.spacing[2]
        
        # 边界框大小
        bbox = region.bbox
        bbox_size_z = (bbox[3] - bbox[0]) * self.spacing[0]
        bbox_size_y = (bbox[4] - bbox[1]) * self.spacing[1]
        bbox_size_x = (bbox[5] - bbox[2]) * self.spacing[2]
        
        features['bbox_size_z'] = bbox_size_z
        features['bbox_size_y'] = bbox_size_y
        features['bbox_size_x'] = bbox_size_x
        features['bbox_max_dim'] = max(bbox_size_z, bbox_size_y, bbox_size_x)
        features['bbox_min_dim'] = min(bbox_size_z, bbox_size_y, bbox_size_x)
        
        return features
    
    def _extract_intensity_features(self, region, probability_map: np.ndarray) -> Dict[str, float]:
        """强度（概率）特征"""
        features = {}
        
        # 获取区域内的概率值
        mask = region.image
        prob_region = probability_map[region.slice][mask]
        
        if len(prob_region) > 0:
            features['prob_mean'] = float(np.mean(prob_region))
            features['prob_std'] = float(np.std(prob_region))
            features['prob_max'] = float(np.max(prob_region))
            features['prob_min'] = float(np.min(prob_region))
            features['prob_median'] = float(np.median(prob_region))
            
            # 概率分布特征
            features['prob_entropy'] = float(self._calculate_entropy(prob_region))
            
            # 分位数特征
            q1, q3 = np.percentile(prob_region, [25, 75])
            features['prob_iqr'] = float(q3 - q1)
            features['prob_skewness'] = float(self._calculate_skewness(prob_region))
            features['prob_kurtosis'] = float(self._calculate_kurtosis(prob_region))
        
        return features
    
    def _extract_shape_features(self, region) -> Dict[str, float]:
        """形状特征"""
        features = {}
        
        # 体积
        volume = region.area
        
        # 等效球半径
        eq_radius = (3 * volume / (4 * np.pi)) ** (1/3)
        
        # 主轴长度
        if hasattr(region, 'major_axis_length'):
            major_axis = region.major_axis_length
            minor_axis = region.minor_axis_length
            
            features['major_axis'] = float(major_axis * np.mean(self.spacing))
            features['minor_axis'] = float(minor_axis * np.mean(self.spacing))
            
            # 轴比
            if minor_axis > 0:
                features['axis_ratio'] = float(major_axis / minor_axis)
            else:
                features['axis_ratio'] = 1.0
        
        # 球形度
        if volume > 0 and eq_radius > 0:
            # 理想球体表面积
            sphere_surface = 4 * np.pi * eq_radius ** 2
            # 估计表面积
            if hasattr(region, 'perimeter'):
                perimeter = region.perimeter
                if perimeter > 0:
                    features['sphericity'] = float(sphere_surface / perimeter)
                else:
                    features['sphericity'] = 1.0
            else:
                features['sphericity'] = 1.0
        
        # 离心率
        if hasattr(region, 'eccentricity'):
            features['eccentricity'] = float(region.eccentricity)
        
        # 实心度
        if hasattr(region, 'solidity'):
            features['solidity'] = float(region.solidity)
        
        # 凸包比
        if hasattr(region, 'convex_area') and region.convex_area > 0:
            features['convex_ratio'] = float(volume / region.convex_area)
        
        return features
    
    def _extract_context_features(self, region, probability_map: np.ndarray) -> Dict[str, float]:
        """上下文特征 - 分析区域周围的环境"""
        features = {}
        
        # 获取边界框
        bbox = region.bbox
        z_min, z_max, y_min, y_max, x_min, x_max = bbox
        
        # 扩展边界框（上下文区域）
        pad = 5  # 扩展5个像素
        z_min_pad = max(0, z_min - pad)
        z_max_pad = min(probability_map.shape[0], z_max + pad)
        y_min_pad = max(0, y_min - pad)
        y_max_pad = min(probability_map.shape[1], y_max + pad)
        x_min_pad = max(0, x_min - pad)
        x_max_pad = min(probability_map.shape[2], x_max + pad)
        
        # 提取上下文区域
        context_region = probability_map[z_min_pad:z_max_pad, y_min_pad:y_max_pad, x_min_pad:x_max_pad]
        mask = np.zeros_like(context_region, dtype=bool)
        mask[z_min-z_min_pad:z_max-z_min_pad, 
             y_min-y_min_pad:y_max-y_min_pad, 
             x_min-x_min_pad:x_max-x_min_pad] = region.image
        
        # 分析边界区域
        boundary_region = context_region & ~mask
        boundary_probs = context_region[boundary_region]
        
        if len(boundary_probs) > 0:
            features['boundary_prob_mean'] = float(np.mean(boundary_probs))
            features['boundary_prob_std'] = float(np.std(boundary_probs))
            features['boundary_prob_max'] = float(np.max(boundary_probs))
        else:
            features['boundary_prob_mean'] = 0.0
            features['boundary_prob_std'] = 0.0
            features['boundary_prob_max'] = 0.0
        
        # 计算边界清晰度（梯度）
        grad_mag = self._calculate_gradient_magnitude(probability_map, bbox)
        features['boundary_gradient'] = float(grad_mag)
        
        # 距离最近结节
        # TODO: 实现多结节距离分析
        
        return features
    
    def _extract_texture_features(self, region, image: np.ndarray) -> Dict[str, float]:
        """纹理特征（基于原始CT值）"""
        features = {}
        
        # 获取区域内的CT值
        mask = region.image
        image_region = image[region.slice][mask]
        
        if len(image_region) > 0:
            # 基本统计
            features['ct_mean'] = float(np.mean(image_region))
            features['ct_std'] = float(np.std(image_region))
            features['ct_max'] = float(np.max(image_region))
            features['ct_min'] = float(np.min(image_region))
            features['ct_median'] = float(np.median(image_region))
            
            # 分位数
            q1, q3 = np.percentile(image_region, [25, 75])
            features['ct_iqr'] = float(q3 - q1)
            
            # 偏度和峰度
            features['ct_skewness'] = float(self._calculate_skewness(image_region))
            features['ct_kurtosis'] = float(self._calculate_kurtosis(image_region))
        
        return features
    
    def _calculate_entropy(self, values: np.ndarray, bins: int = 10) -> float:
        """计算熵"""
        if len(values) == 0:
            return 0.0
        
        hist, _ = np.histogram(values, bins=bins, density=True)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist))
        
        return entropy
    
    def _calculate_skewness(self, values: np.ndarray) -> float:
        """计算偏度"""
        if len(values) < 3:
            return 0.0
        
        mean_val = np.mean(values)
        std_val = np.std(values)
        
        if std_val == 0:
            return 0.0
        
        skewness = np.mean(((values - mean_val) / std_val) ** 3)
        return skewness
    
    def _calculate_kurtosis(self, values: np.ndarray) -> float:
        """计算峰度"""
        if len(values) < 4:
            return 0.0
        
        mean_val = np.mean(values)
        std_val = np.std(values)
        
        if std_val == 0:
            return 0.0
        
        kurtosis = np.mean(((values - mean_val) / std_val) ** 4) - 3
        return kurtosis
    
    def _calculate_gradient_magnitude(self, image: np.ndarray, bbox: Tuple) -> float:
        """计算边界区域的梯度大小"""
        z_min, z_max, y_min, y_max, x_min, x_max = bbox
        
        # 扩展边界
        pad = 2
        z_min_pad = max(0, z_min - pad)
        z_max_pad = min(image.shape[0], z_max + pad)
        y_min_pad = max(0, y_min - pad)
        y_max_pad = min(image.shape[1], y_max + pad)
        x_min_pad = max(0, x_min - pad)
        x_max_pad = min(image.shape[2], x_max + pad)
        
        # 提取区域
        region = image[z_min_pad:z_max_pad, y_min_pad:y_max_pad, x_min_pad:x_max_pad]
        
        # 计算梯度
        grad_z = np.gradient(region, axis=0)
        grad_y = np.gradient(region, axis=1)
        grad_x = np.gradient(region, axis=2)
        
        grad_mag = np.sqrt(grad_z**2 + grad_y**2 + grad_x**2)
        
        return float(np.mean(grad_mag))


class FalsePositiveClassifier(nn.Module):
    """
    假阳性分类器
    基于提取的特征区分真假阳性
    """
    
    def __init__(
        self,
        input_size: int = 30,
        hidden_sizes: Tuple[int] = (128, 64, 32),
        dropout: float = 0.3
    ):
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            prev_size = hidden_size
        
        # 输出层
        layers.append(nn.Linear(prev_size, 2))
        
        self.network = nn.Sequential(*layers)
        
        # 特征归一化参数
        self.feature_stats = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """预测概率"""
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            return probs
    
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """预测类别"""
        probs = self.predict_proba(x)
        return (probs[:, 1] > threshold).long()


class EnhancedPostProcessor:
    """
    增强版后处理器
    包含多级假阳性抑制策略
    """
    
    def __init__(
        self,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        min_volume_mm3: float = 27.0,  # 3mm^3
        max_volume_mm3: float = 100000.0,
        confidence_thresholds: Dict[str, float] = None,
        use_fp_classifier: bool = True
    ):
        self.spacing = spacing
        self.min_volume_mm3 = min_volume_mm3
        self.max_volume_mm3 = max_volume_mm3
        self.use_fp_classifier = use_fp_classifier
        
        # 默认置信度阈值（按风险等级）
        self.confidence_thresholds = confidence_thresholds or {
            'high_risk': 0.85,
            'medium_risk': 0.6,
            'low_risk': 0.4
        }
        
        # 特征提取器
        self.feature_extractor = FeatureExtractor3D(spacing)
        
        # 假阳性分类器（可选）
        self.fp_classifier = None
        if use_fp_classifier:
            self.fp_classifier = FalsePositiveClassifier()
    
    def process(
        self,
        probability_map: np.ndarray,
        original_image: Optional[np.ndarray] = None,
        primary_threshold: float = 0.5,
        secondary_threshold: float = 0.3
    ) -> Tuple[List[CandidateRegion], np.ndarray]:
        """
        多级后处理流程
        
        1. 初级阈值分割
        2. 形态学处理
        3. 小物体移除
        4. 特征提取
        5. 假阳性分类
        6. 多阈值验证
        
        Args:
            probability_map: 模型输出的概率图 [D, H, W]
            original_image: 原始CT图像（可选，用于纹理特征）
            primary_threshold: 主阈值
            secondary_threshold: 次级阈值（用于边界分析）
        
        Returns:
            (候选区域列表, 最终二值掩码)
        """
        import time
        start_time = time.time()
        
        # 步骤1: 初级阈值分割
        binary_primary = probability_map > primary_threshold
        
        # 步骤2: 形态学处理
        binary_processed = self._morphological_processing(binary_primary)
        
        # 步骤3: 移除过小和过大的物体
        min_voxels = int(self.min_volume_mm3 / np.prod(self.spacing))
        max_voxels = int(self.max_volume_mm3 / np.prod(self.spacing))
        
        binary_filtered = self._filter_by_size(binary_processed, min_voxels, max_voxels)
        
        # 步骤4: 连通区域分析和特征提取
        candidates = self._extract_candidates(
            binary_filtered, 
            probability_map, 
            original_image
        )
        
        # 步骤5: 假阳性抑制（多级）
        filtered_candidates = self._multi_stage_fp_suppression(
            candidates, 
            probability_map
        )
        
        # 生成最终掩码
        final_mask = self._candidates_to_mask(filtered_candidates, probability_map.shape)
        
        elapsed = time.time() - start_time
        print(f"后处理完成: {len(filtered_candidates)}个候选区域, 耗时{elapsed:.3f}秒")
        
        return filtered_candidates, final_mask
    
    def _morphological_processing(self, binary: np.ndarray) -> np.ndarray:
        """形态学处理"""
        # 3D形态学操作
        # 先膨胀再腐蚀，填充小孔洞
        selem = ball(1)  # 3D结构元素
        
        # 小空洞填充
        dilated = binary_dilation(binary, selem)
        
        return dilated
    
    def _filter_by_size(
        self, 
        binary: np.ndarray, 
        min_voxels: int, 
        max_voxels: int
    ) -> np.ndarray:
        """按大小过滤物体"""
        # 标记连通区域
        labeled = label(binary)
        
        # 计算每个区域的大小
        region_sizes = np.bincount(labeled.flatten())
        region_sizes[0] = 0  # 背景
        
        # 保留大小在范围内的区域
        valid_regions = (region_sizes >= min_voxels) & (region_sizes <= max_voxels)
        
        # 生成新的二值图像
        result = valid_regions[labeled]
        
        return result
    
    def _extract_candidates(
        self,
        binary: np.ndarray,
        probability_map: np.ndarray,
        original_image: Optional[np.ndarray]
    ) -> List[CandidateRegion]:
        """提取候选区域"""
        candidates = []
        
        labeled = label(binary)
        regions = regionprops(labeled, intensity_image=probability_map)
        
        for region_id, region in enumerate(regions, 1):
            # 计算体积和直径
            volume = region.area * np.prod(self.spacing)
            diameter = (6 * volume / np.pi) ** (1/3)
            
            # 获取概率统计
            prob_region = probability_map[region.slice][region.image]
            max_confidence = float(np.max(prob_region)) if len(prob_region) > 0 else 0.0
            mean_confidence = float(np.mean(prob_region)) if len(prob_region) > 0 else 0.0
            
            # 提取特征
            features = self.feature_extractor.extract_all_features(
                region, 
                probability_map, 
                original_image
            )
            
            # 计算质心（转换为mm）
            centroid = region.centroid
            center = (
                float(centroid[0] * self.spacing[0]),
                float(centroid[1] * self.spacing[1]),
                float(centroid[2] * self.spacing[2])
            )
            
            # 边界框（转换为mm）
            bbox = region.bbox  # (z_min, z_max, y_min, y_max, x_min, x_max)
            bbox_mm = (
                float(bbox[0] * self.spacing[0]),
                float(bbox[1] * self.spacing[0]),
                float(bbox[2] * self.spacing[1]),
                float(bbox[3] * self.spacing[1]),
                float(bbox[4] * self.spacing[2]),
                float(bbox[5] * self.spacing[2]),
            )
            
            candidate = CandidateRegion(
                region_id=region_id,
                center=center,
                bbox=bbox_mm,
                volume=volume,
                diameter=diameter,
                max_confidence=max_confidence,
                mean_confidence=mean_confidence,
                features=features
            )
            
            candidates.append(candidate)
        
        # 按置信度排序
        candidates.sort(key=lambda x: x.max_confidence, reverse=True)
        
        return candidates
    
    def _multi_stage_fp_suppression(
        self,
        candidates: List[CandidateRegion],
        probability_map: np.ndarray
    ) -> List[CandidateRegion]:
        """
        多级假阳性抑制
        
        级别1: 基于置信度和大小的简单过滤
        级别2: 基于特征的规则过滤
        级别3: 假阳性分类器（可选）
        """
        filtered = candidates.copy()
        
        # 级别1: 基础过滤
        filtered = [
            c for c in filtered
            if self._passes_basic_filter(c)
        ]
        print(f"基础过滤后剩余: {len(filtered)}个")
        
        # 级别2: 特征规则过滤
        filtered = [
            c for c in filtered
            if self._passes_feature_filter(c)
        ]
        print(f"特征过滤后剩余: {len(filtered)}个")
        
        # 级别3: 假阳性分类器
        if self.fp_classifier is not None and len(filtered) > 0:
            filtered = self._classifier_filter(filtered)
            print(f"分类器过滤后剩余: {len(filtered)}个")
        
        # 计算假阳性分数
        for candidate in filtered:
            candidate.false_positive_score = self._calculate_fp_score(candidate)
        
        return filtered
    
    def _passes_basic_filter(self, candidate: CandidateRegion) -> bool:
        """基础过滤"""
        # 体积范围
        if candidate.volume < self.min_volume_mm3:
            return False
        if candidate.volume > self.max_volume_mm3:
            return False
        
        # 最小置信度
        if candidate.max_confidence < 0.3:
            return False
        
        return True
    
    def _passes_feature_filter(self, candidate: CandidateRegion) -> bool:
        """基于特征的规则过滤"""
        features = candidate.features or {}
        
        # 边界梯度检查 - 真结节通常有清晰边界
        boundary_gradient = features.get('boundary_gradient', 0.5)
        if boundary_gradient < 0.01 and candidate.max_confidence < 0.7:
            return False
        
        # 球形度检查 - 真结节通常更接近球形
        sphericity = features.get('sphericity', 0.5)
        if sphericity < 0.3 and candidate.diameter > 10:
            # 大物体但球形度低可能是血管
            if candidate.max_confidence < 0.8:
                return False
        
        # 概率分布检查 - 真结节概率分布更集中
        prob_std = features.get('prob_std', 0.2)
        if prob_std < 0.05 and candidate.max_confidence < 0.6:
            # 概率分布过于均匀可能是噪声
            return False
        
        return True
    
    def _classifier_filter(self, candidates: List[CandidateRegion]) -> List[CandidateRegion]:
        """使用分类器过滤"""
        # TODO: 实现分类器推理
        # 这里简化处理，实际需要训练好的模型
        return candidates
    
    def _calculate_fp_score(self, candidate: CandidateRegion) -> float:
        """
        计算假阳性分数（0-1）
        分数越高，越可能是假阳性
        """
        score = 0.0
        features = candidate.features or {}
        
        # 置信度低的更可能是假阳性
        if candidate.max_confidence < 0.5:
            score += 0.3 * (1 - candidate.max_confidence)
        
        # 体积小的可能是假阳性
        if candidate.volume < 50:  # 小于50mm^3
            score += 0.2
        
        # 边界梯度低的可能是假阳性
        boundary_gradient = features.get('boundary_gradient', 0.5)
        if boundary_gradient < 0.05:
            score += 0.2
        
        # 球形度低的可能是血管
        sphericity = features.get('sphericity', 0.5)
        if sphericity < 0.4:
            score += 0.15
        
        # 概率标准差低的可能是噪声
        prob_std = features.get('prob_std', 0.2)
        if prob_std < 0.05:
            score += 0.15
        
        return min(1.0, score)
    
    def _candidates_to_mask(
        self,
        candidates: List[CandidateRegion],
        shape: Tuple[int, int, int]
    ) -> np.ndarray:
        """将候选区域转换为二值掩码"""
        mask = np.zeros(shape, dtype=np.uint8)
        
        for candidate in candidates:
            # 从mm转换回voxel
            z_min = int(candidate.bbox[0] / self.spacing[0])
            z_max = int(candidate.bbox[1] / self.spacing[0])
            y_min = int(candidate.bbox[2] / self.spacing[1])
            y_max = int(candidate.bbox[3] / self.spacing[1])
            x_min = int(candidate.bbox[4] / self.spacing[2])
            x_max = int(candidate.bbox[5] / self.spacing[2])
            
            # 确保在范围内
            z_min = max(0, z_min)
            z_max = min(shape[0], z_max)
            y_min = max(0, y_min)
            y_max = min(shape[1], y_max)
            x_min = max(0, x_min)
            x_max = min(shape[2], x_max)
            
            # 标记区域
            mask[z_min:z_max, y_min:y_max, x_min:x_max] = 1
        
        return mask
    
    def candidates_to_nodule_dicts(
        self,
        candidates: List[CandidateRegion]
    ) -> List[Dict[str, Any]]:
        """将候选区域转换为结节字典格式（用于API输出）"""
        nodules = []
        
        for candidate in candidates:
            # 根据大小和置信度确定风险等级
            risk = self._determine_risk_level(candidate)
            
            nodule = {
                'id': candidate.region_id,
                'center': {
                    'x': candidate.center[2],
                    'y': candidate.center[1],
                    'z': candidate.center[0]
                },
                'bbox': {
                    'x_min': candidate.bbox[4],
                    'x_max': candidate.bbox[5],
                    'y_min': candidate.bbox[2],
                    'y_max': candidate.bbox[3],
                    'z_min': candidate.bbox[0],
                    'z_max': candidate.bbox[1]
                },
                'volume_mm3': candidate.volume,
                'diameter_mm': candidate.diameter,
                'max_confidence': candidate.max_confidence,
                'mean_confidence': candidate.mean_confidence,
                'malignancy_risk': risk,
                'false_positive_score': candidate.false_positive_score
            }
            
            nodules.append(nodule)
        
        # 按置信度排序
        nodules.sort(key=lambda x: x['max_confidence'], reverse=True)
        
        return nodules
    
    def _determine_risk_level(self, candidate: CandidateRegion) -> str:
        """确定恶性风险等级"""
        diameter = candidate.diameter
        confidence = candidate.max_confidence
        
        if diameter > 15:
            if confidence > 0.8:
                return "高风险"
            elif confidence > 0.6:
                return "中高风险"
            else:
                return "中等风险"
        elif diameter > 8:
            if confidence > 0.8:
                return "中高风险"
            elif confidence > 0.6:
                return "中等风险"
            else:
                return "低风险"
        else:
            if confidence > 0.8:
                return "中等风险"
            else:
                return "低风险"
