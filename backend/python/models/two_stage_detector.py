import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from functools import partial


@dataclass
class DetectionConfig:
    """检测配置"""
    # 快速筛选配置
    fast_threshold: float = 0.1  # 快速筛选阈值（较低）
    min_candidate_size: int = 4   # 最小候选区域大小
    max_candidates: int = 100     # 最大候选区域数
    
    # 精细识别配置
    roi_size: Tuple[int, int, int] = (32, 32, 32)  # ROI提取大小
    small_nodule_threshold: float = 6.0  # 小结节阈值（mm）
    
    # 小目标加权配置
    small_object_weight: float = 3.0   # 小结节权重
    medium_object_weight: float = 1.5  # 中结节权重
    large_object_weight: float = 1.0   # 大结节权重
    
    # 模型配置
    fast_model_channels: int = 16      # 快速模型通道数
    fine_model_channels: int = 64       # 精细模型通道数
    use_attention: bool = True           # 是否使用注意力机制


@dataclass
class CandidateRegion:
    """候选区域"""
    id: int
    center: Tuple[int, int, int]  # (z, y, x)
    size: Tuple[int, int, int]    # (d, h, w)
    bounding_box: Tuple[int, int, int, int, int, int]  # z_min, z_max, y_min, y_max, x_min, x_max
    confidence: float
    is_small: bool = False        # 是否为小结节
    volume_voxels: int = 0
    diameter_mm: float = 0.0


@dataclass
class TwoStageDetectionResult:
    """两级检测结果"""
    success: bool
    
    # 第一阶段结果
    stage1_candidates: List[CandidateRegion] = field(default_factory=list)
    stage1_time_ms: float = 0.0
    
    # 第二阶段结果
    stage2_detections: List[Dict[str, Any]] = field(default_factory=list)
    stage2_time_ms: float = 0.0
    
    # 最终结果
    final_nodules: List[Dict[str, Any]] = field(default_factory=list)
    total_time_ms: float = 0.0
    
    # 统计
    small_nodules_count: int = 0
    medium_nodules_count: int = 0
    large_nodules_count: int = 0


# ==================== 第一阶段：快速筛选模型 ====================

class Lightweight3DUNet(nn.Module):
    """轻量级3D U-Net，用于快速筛选"""
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 16,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        
        # 编码器（简化，减少层数和通道）
        self.enc1 = self._conv_block(in_channels, base_channels)
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.enc3 = self._conv_block(base_channels * 2, base_channels * 4)
        
        # 池化
        self.pool = nn.MaxPool3d(2, 2)
        
        # 瓶颈
        self.bottleneck = self._conv_block(base_channels * 4, base_channels * 8)
        
        # 解码器（简化）
        self.upconv3 = nn.ConvTranspose3d(base_channels * 8, base_channels * 4, 2, 2)
        self.dec3 = self._conv_block(base_channels * 8, base_channels * 4)
        
        self.upconv2 = nn.ConvTranspose3d(base_channels * 4, base_channels * 2, 2, 2)
        self.dec2 = self._conv_block(base_channels * 4, base_channels * 2)
        
        self.upconv1 = nn.ConvTranspose3d(base_channels * 2, base_channels, 2, 2)
        self.dec1 = self._conv_block(base_channels * 2, base_channels)
        
        # 输出层
        self.final_conv = nn.Conv3d(base_channels, out_channels, 1)
        
        # Dropout
        self.dropout = nn.Dropout3d(dropout_rate) if dropout_rate > 0 else nn.Identity()
    
    def _conv_block(self, in_channels: int, out_channels: int) -> nn.Module:
        """简化的卷积块"""
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 编码器
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        
        # 瓶颈
        bottleneck = self.bottleneck(self.pool(enc3))
        bottleneck = self.dropout(bottleneck)
        
        # 解码器
        dec3 = self.upconv3(bottleneck)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)
        
        # 输出
        out = self.final_conv(dec1)
        return torch.sigmoid(out)


# ==================== 第二阶段：精细识别模型 ====================

class SmallObjectAttention(nn.Module):
    """小目标注意力模块"""
    
    def __init__(self, in_channels: int, reduction: int = 8):
        super().__init__()
        
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )
        
        # 空间注意力 - 特别关注小目标区域
        self.spatial_attention = nn.Sequential(
            nn.Conv3d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )
        
        # 小目标增强 - 多尺度特征
        self.multi_scale = nn.ModuleList([
            nn.Conv3d(in_channels, in_channels // 4, 1),  # 1x1
            nn.Conv3d(in_channels, in_channels // 4, 3, padding=1),  # 3x3
            nn.Conv3d(in_channels, in_channels // 4, 5, padding=2),  # 5x5
            nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Conv3d(in_channels, in_channels // 4, 1)
            )  # 全局上下文
        ])
        
        self.fusion = nn.Conv3d(in_channels // 4 * 4, in_channels, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 通道注意力
        ca = self.channel_attention(x)
        x_ca = x * ca
        
        # 空间注意力
        avg_out = torch.mean(x_ca, dim=1, keepdim=True)
        max_out, _ = torch.max(x_ca, dim=1, keepdim=True)
        sa_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(sa_input)
        x_sa = x_ca * sa
        
        # 多尺度特征
        multi_scale_features = []
        for scale in self.multi_scale:
            feat = scale(x_sa)
            if feat.shape[2:] != x_sa.shape[2:]:
                feat = F.interpolate(feat, size=x_sa.shape[2:], mode='trilinear', align_corners=False)
            multi_scale_features.append(feat)
        
        multi_scale_out = torch.cat(multi_scale_features, dim=1)
        multi_scale_out = self.fusion(multi_scale_out)
        
        # 残差连接
        return x + multi_scale_out


class FineGrainedDetector(nn.Module):
    """精细识别检测器 - 特别优化小目标检测"""
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        roi_size: Tuple[int, int, int] = (32, 32, 32),
        use_attention: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.roi_size = roi_size
        self.use_attention = use_attention
        
        # 特征提取器
        self.features = self._build_feature_extractor()
        
        # 小目标注意力
        if use_attention:
            self.attention = SmallObjectAttention(base_channels * 2)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(base_channels * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 2)  # 2分类：真结节/假阳性
        )
        
        # 分割头（精细分割）
        self.segmentor = nn.Sequential(
            nn.Conv3d(base_channels * 2, base_channels, 3, padding=1),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels, out_channels, 1)
        )
        
        # 回归头（边界框精修）
        self.regressor = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(base_channels * 2, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 6)  # (dz, dh, dw, dx, dy, dz_offset)
        )
    
    def _build_feature_extractor(self) -> nn.Module:
        """构建特征提取器"""
        layers = []
        in_ch = self.in_channels
        out_ch = self.base_channels
        
        # Stage 1
        layers.extend([
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2, 2)
        ])
        in_ch = out_ch
        out_ch *= 2
        
        # Stage 2
        layers.extend([
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2, 2)
        ])
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: 输入ROI (B, C, D, H, W)
        
        Returns:
            class_logits: 分类logits (B, 2)
            seg_logits: 分割logits (B, 1, D, H, W)
            reg_logits: 回归logits (B, 6)
        """
        # 特征提取
        features = self.features(x)
        
        # 小目标注意力增强
        if self.use_attention:
            features = self.attention(features)
        
        # 分类
        class_logits = self.classifier(features)
        
        # 分割（上采样到原始ROI大小）
        seg_features = F.interpolate(
            features,
            size=self.roi_size,
            mode='trilinear',
            align_corners=False
        )
        seg_logits = self.segmentor(seg_features)
        
        # 回归
        reg_logits = self.regressor(features)
        
        return class_logits, seg_logits, reg_logits


# ==================== 候选区域提取器 ====================

class CandidateExtractor:
    """候选区域提取器"""
    
    def __init__(
        self,
        config: DetectionConfig,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ):
        self.config = config
        self.spacing = spacing
        
        # 结构元素
        import scipy.ndimage as ndi
        self._struct_elem = ndi.generate_binary_structure(3, 1)
    
    def extract_candidates(
        self,
        probability_map: np.ndarray,
        threshold: Optional[float] = None
    ) -> List[CandidateRegion]:
        """
        从概率图提取候选区域
        
        Args:
            probability_map: 概率图 (D, H, W)
            threshold: 阈值（默认使用配置中的）
        
        Returns:
            候选区域列表
        """
        import scipy.ndimage as ndi
        
        threshold = threshold or self.config.fast_threshold
        
        # 二值化
        binary = (probability_map > threshold).astype(np.int32)
        
        # 形态学处理 - 去除微小噪点
        binary = ndi.binary_opening(binary, structure=self._struct_elem, iterations=1)
        
        # 连通区域分析
        labeled_array, num_features = ndi.label(binary, structure=self._struct_elem)
        
        if num_features == 0:
            return []
        
        candidates = []
        
        # 计算每个区域的属性
        for label in range(1, num_features + 1):
            mask = (labeled_array == label)
            
            # 获取边界框
            coords = np.where(mask)
            if len(coords[0]) == 0:
                continue
            
            z_min, z_max = coords[0].min(), coords[0].max()
            y_min, y_max = coords[1].min(), coords[1].max()
            x_min, x_max = coords[2].min(), coords[2].max()
            
            # 计算中心
            center_z = (z_min + z_max) / 2
            center_y = (y_min + y_max) / 2
            center_x = (x_min + x_max) / 2
            
            # 计算大小
            size_d = z_max - z_min + 1
            size_h = y_max - y_min + 1
            size_w = x_max - x_min + 1
            
            # 体积
            volume_voxels = int(np.sum(mask))
            
            # 平均置信度
            avg_confidence = float(np.mean(probability_map[mask]))
            max_confidence = float(np.max(probability_map[mask]))
            
            # 计算直径（物理单位）
            # 假设近似球体
            physical_volume = volume_voxels * np.prod(self.spacing)
            radius = (3 * physical_volume / (4 * np.pi)) ** (1/3)
            diameter_mm = 2 * radius
            
            # 判断是否为小结节
            is_small = diameter_mm < self.config.small_nodule_threshold
            
            candidate = CandidateRegion(
                id=len(candidates),
                center=(int(round(center_z)), int(round(center_y)), int(round(center_x))),
                size=(size_d, size_h, size_w),
                bounding_box=(z_min, z_max, y_min, y_max, x_min, x_max),
                confidence=max_confidence,
                is_small=is_small,
                volume_voxels=volume_voxels,
                diameter_mm=diameter_mm
            )
            
            candidates.append(candidate)
        
        # 过滤太小的候选
        candidates = [
            c for c in candidates 
            if c.volume_voxels >= self.config.min_candidate_size
        ]
        
        # 按置信度排序，取前N个
        candidates.sort(key=lambda x: x.confidence, reverse=True)
        candidates = candidates[:self.config.max_candidates]
        
        # 重新编号
        for i, c in enumerate(candidates):
            c.id = i
        
        return candidates


# ==================== ROI提取器 ====================

class ROIExtractor:
    """ROI提取器 - 支持从3D图像中提取候选区域"""
    
    def __init__(
        self,
        roi_size: Tuple[int, int, int] = (32, 32, 32),
        padding_value: float = -1000.0  # HU背景值
    ):
        self.roi_size = roi_size
        self.padding_value = padding_value
    
    def extract_roi(
        self,
        image: np.ndarray,
        center: Tuple[int, int, int],  # (z, y, x)
        size: Optional[Tuple[int, int, int]] = None
    ) -> np.ndarray:
        """
        提取ROI
        
        Args:
            image: 3D图像 (D, H, W)
            center: 中心坐标 (z, y, x)
            size: ROI大小（默认使用roi_size）
        
        Returns:
            ROI数据 (D, H, W)
        """
        size = size or self.roi_size
        d, h, w = size
        cz, cy, cx = center
        
        # 计算边界
        z_start = cz - d // 2
        y_start = cy - h // 2
        x_start = cx - w // 2
        
        z_end = z_start + d
        y_end = y_start + h
        x_end = x_start + w
        
        # 创建ROI
        roi = np.full((d, h, w), self.padding_value, dtype=image.dtype)
        
        # 计算需要复制的区域
        image_d, image_h, image_w = image.shape
        
        # 图像中的有效区域
        img_z_min = max(0, z_start)
        img_z_max = min(image_d, z_end)
        img_y_min = max(0, y_start)
        img_y_max = min(image_h, y_end)
        img_x_min = max(0, x_start)
        img_x_max = min(image_w, x_end)
        
        # ROI中的对应区域
        roi_z_min = max(0, -z_start)
        roi_z_max = roi_z_min + (img_z_max - img_z_min)
        roi_y_min = max(0, -y_start)
        roi_y_max = roi_y_min + (img_y_max - img_y_min)
        roi_x_min = max(0, -x_start)
        roi_x_max = roi_x_min + (img_x_max - img_x_min)
        
        # 复制数据
        if img_z_max > img_z_min and img_y_max > img_y_min and img_x_max > img_x_min:
            roi[roi_z_min:roi_z_max, roi_y_min:roi_y_max, roi_x_min:roi_x_max] = \
                image[img_z_min:img_z_max, img_y_min:img_y_max, img_x_min:img_x_max]
        
        return roi
    
    def extract_rois_batch(
        self,
        image: np.ndarray,
        candidates: List[CandidateRegion],
        device: str = 'cpu'
    ) -> torch.Tensor:
        """
        批量提取ROI并转换为Tensor
        
        Args:
            image: 3D图像
            candidates: 候选区域列表
            device: 目标设备
        
        Returns:
            ROI Tensor (N, 1, D, H, W)
        """
        if not candidates:
            return torch.empty((0, 1, *self.roi_size), device=device)
        
        rois = []
        for candidate in candidates:
            roi = self.extract_roi(image, candidate.center)
            rois.append(roi)
        
        # 转换为Tensor
        roi_tensor = torch.tensor(np.stack(rois), dtype=torch.float32, device=device)
        
        # 添加通道维度
        roi_tensor = roi_tensor.unsqueeze(1)
        
        # 预处理（归一化）
        roi_tensor = torch.clamp(roi_tensor, -1000, 400)
        roi_tensor = (roi_tensor + 1000) / 1400
        
        return roi_tensor


# ==================== 小目标加权损失 ====================

class SmallObjectWeightedLoss(nn.Module):
    """小目标加权损失函数"""
    
    def __init__(
        self,
        small_weight: float = 3.0,
        medium_weight: float = 1.5,
        large_weight: float = 1.0,
        small_threshold_mm: float = 6.0,
        medium_threshold_mm: float = 10.0,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ):
        super().__init__()
        
        self.small_weight = small_weight
        self.medium_weight = medium_weight
        self.large_weight = large_weight
        self.small_threshold_mm = small_threshold_mm
        self.medium_threshold_mm = medium_threshold_mm
        self.spacing = spacing
        
        # 基础损失函数
        self.bce_loss = nn.BCELoss(reduction='none')
        self.dice_loss = self._dice_loss
    
    def _dice_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        smooth: float = 1e-5
    ) -> torch.Tensor:
        """Dice损失"""
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        dice = (2. * intersection + smooth) / (union + smooth)
        return 1 - dice
    
    def _calculate_weights(
        self,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        根据目标大小计算权重
        
        Args:
            target: 目标mask (B, 1, D, H, W)
        
        Returns:
            权重Tensor (B, 1, D, H, W)
        """
        batch_size = target.shape[0]
        weights = torch.ones_like(target)
        
        for b in range(batch_size):
            target_b = target[b, 0]  # (D, H, W)
            
            # 计算该样本中目标的大小
            num_voxels = int(target_b.sum())
            
            if num_voxels == 0:
                continue
            
            # 转换为物理体积
            physical_volume = num_voxels * np.prod(self.spacing)
            radius = (3 * physical_volume / (4 * np.pi)) ** (1/3)
            diameter_mm = 2 * radius
            
            # 确定权重
            if diameter_mm < self.small_threshold_mm:
                weights[b] = self.small_weight
            elif diameter_mm < self.medium_threshold_mm:
                weights[b] = self.medium_weight
            else:
                weights[b] = self.large_weight
        
        return weights
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: 预测概率 (B, 1, D, H, W)
            target: 目标mask (B, 1, D, H, W)
        
        Returns:
            加权损失
        """
        # 计算基础损失
        bce = self.bce_loss(pred, target)
        dice = self._dice_loss(pred, target)
        
        # 计算小目标权重
        weights = self._calculate_weights(target)
        
        # 应用权重
        weighted_bce = (bce * weights).mean()
        
        # 组合损失
        total_loss = 0.5 * weighted_bce + 0.5 * dice
        
        return total_loss


# ==================== 两级检测器 ====================

class TwoStageNoduleDetector:
    """
    两级肺结节检测器
    
    第一阶段：快速筛选（轻量级模型）
    - 输入：完整CT图像
    - 输出：候选区域列表
    
    第二阶段：精细识别（针对小目标优化）
    - 输入：候选区域ROI
    - 输出：精细分类、分割、回归
    
    特点：
    - 小结节加权检测
    - 假阳性抑制
    - 高性能推理
    """
    
    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        fast_model: Optional[Lightweight3DUNet] = None,
        fine_model: Optional[FineGrainedDetector] = None,
        device: str = None,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ):
        self.config = config or DetectionConfig()
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.spacing = spacing
        
        # 模型
        self.fast_model = fast_model or Lightweight3DUNet(
            in_channels=1,
            out_channels=1,
            base_channels=self.config.fast_model_channels
        )
        self.fast_model.to(self.device)
        self.fast_model.eval()
        
        self.fine_model = fine_model or FineGrainedDetector(
            in_channels=1,
            out_channels=1,
            base_channels=self.config.fine_model_channels,
            roi_size=self.config.roi_size,
            use_attention=self.config.use_attention
        )
        self.fine_model.to(self.device)
        self.fine_model.eval()
        
        # 组件
        self.candidate_extractor = CandidateExtractor(self.config, spacing)
        self.roi_extractor = ROIExtractor(self.config.roi_size)
        
        # 小目标加权损失（用于训练，推理时不使用）
        self.loss_fn = SmallObjectWeightedLoss(
            small_weight=self.config.small_object_weight,
            medium_weight=self.config.medium_object_weight,
            large_weight=self.config.large_object_weight,
            small_threshold_mm=self.config.small_nodule_threshold,
            spacing=spacing
        )
        
        # 统计
        self._stats = {
            'stage1_inferences': 0,
            'stage2_inferences': 0,
            'total_candidates': 0,
            'small_nodules_detected': 0,
        }
    
    def load_weights(
        self,
        fast_model_path: Optional[str] = None,
        fine_model_path: Optional[str] = None
    ) -> bool:
        """加载模型权重"""
        success = True
        
        if fast_model_path and os.path.exists(fast_model_path):
            try:
                state_dict = torch.load(fast_model_path, map_location=self.device)
                self.fast_model.load_state_dict(state_dict)
                print(f"快速筛选模型加载成功: {fast_model_path}")
            except Exception as e:
                print(f"加载快速筛选模型失败: {e}")
                success = False
        
        if fine_model_path and os.path.exists(fine_model_path):
            try:
                state_dict = torch.load(fine_model_path, map_location=self.device)
                self.fine_model.load_state_dict(state_dict)
                print(f"精细识别模型加载成功: {fine_model_path}")
            except Exception as e:
                print(f"加载精细识别模型失败: {e}")
                success = False
        
        return success
    
    def _preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """预处理图像"""
        # 归一化
        image = np.clip(image, -1000, 400)
        image = (image + 1000) / 1400
        
        # 转换为Tensor
        tensor = torch.tensor(image, dtype=torch.float32, device=self.device)
        
        # 添加批次和通道维度
        tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
        
        return tensor
    
    def _run_stage1(
        self,
        image: np.ndarray,
        use_sliding_window: bool = True
    ) -> Tuple[np.ndarray, List[CandidateRegion], float]:
        """
        第一阶段：快速筛选
        
        Returns:
            (概率图, 候选区域列表, 耗时ms)
        """
        start_time = time.time()
        
        # 预处理
        input_tensor = self._preprocess_image(image)
        
        # 推理
        with torch.no_grad():
            if use_sliding_window and input_tensor.shape[2:] > (128, 128, 128):
                # 大图像使用滑动窗口
                probability_map = self._sliding_window_inference(input_tensor, self.fast_model)
            else:
                # 小图像直接推理
                output = self.fast_model(input_tensor)
                probability_map = output[0, 0].cpu().numpy()
        
        # 提取候选区域
        candidates = self.candidate_extractor.extract_candidates(probability_map)
        
        # 更新统计
        self._stats['stage1_inferences'] += 1
        self._stats['total_candidates'] += len(candidates)
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return probability_map, candidates, elapsed_ms
    
    def _sliding_window_inference(
        self,
        input_tensor: torch.Tensor,
        model: nn.Module,
        window_size: Tuple[int, int, int] = (128, 128, 128),
        overlap: Tuple[int, int, int] = (32, 32, 32)
    ) -> np.ndarray:
        """滑动窗口推理"""
        _, _, d, h, w = input_tensor.shape
        wd, wh, ww = window_size
        od, oh, ow = overlap
        
        # 步长
        sd = wd - od
        sh = wh - oh
        sw = ww - ow
        
        # 初始化输出
        output = torch.zeros((1, 1, d, h, w), device=self.device)
        counts = torch.zeros((1, 1, d, h, w), device=self.device)
        
        # 生成窗口
        windows = []
        for z in range(0, max(1, d - wd), sd):
            for y in range(0, max(1, h - wh), sh):
                for x in range(0, max(1, w - ww), sw):
                    # 调整最后一个窗口
                    z_actual = min(z, d - wd) if d > wd else 0
                    y_actual = min(y, h - wh) if h > wh else 0
                    x_actual = min(x, w - ww) if w > ww else 0
                    
                    # 避免重复
                    window_key = (z_actual, y_actual, x_actual)
                    if window_key not in [w[:3] for w in windows]:
                        windows.append((z_actual, y_actual, x_actual, wd, wh, ww))
        
        # 推理每个窗口
        for z, y, x, wz, wy, wx in windows:
            # 提取窗口
            window_input = input_tensor[:, :, z:z+wz, y:y+wy, x:x+wx]
            
            # padding如果需要
            if window_input.shape[2:] != (wz, wy, wx):
                pad_d = wz - window_input.shape[2]
                pad_h = wy - window_input.shape[3]
                pad_w = wx - window_input.shape[4]
                
                window_input = F.pad(
                    window_input,
                    (0, pad_w, 0, pad_h, 0, pad_d),
                    mode='constant',
                    value=0
                )
            
            # 推理
            with torch.no_grad():
                window_output = model(window_input)
            
            # 累加
            output[:, :, z:z+wz, y:y+wy, x:x+wx] += window_output
            counts[:, :, z:z+wz, y:y+wy, x:x+wx] += 1
        
        # 归一化
        output = output / torch.maximum(counts, torch.ones_like(counts))
        
        return output[0, 0].cpu().numpy()
    
    def _run_stage2(
        self,
        image: np.ndarray,
        candidates: List[CandidateRegion]
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        第二阶段：精细识别
        
        Returns:
            (检测结果列表, 耗时ms)
        """
        start_time = time.time()
        
        if not candidates:
            return [], (time.time() - start_time) * 1000
        
        # 提取ROI
        roi_tensor = self.roi_extractor.extract_rois_batch(
            image, candidates, self.device
        )
        
        if roi_tensor.shape[0] == 0:
            return [], (time.time() - start_time) * 1000
        
        # 推理
        with torch.no_grad():
            class_logits, seg_logits, reg_logits = self.fine_model(roi_tensor)
            
            # 计算概率
            class_probs = F.softmax(class_logits, dim=1)  # (N, 2)
            seg_probs = torch.sigmoid(seg_logits)  # (N, 1, D, H, W)
        
        # 处理每个候选
        detections = []
        small_count = 0
        
        for i, candidate in enumerate(candidates):
            # 分类概率
            nodule_prob = float(class_probs[i, 1].item())  # 真结节概率
            fp_prob = float(class_probs[i, 0].item())     # 假阳性概率
            
            # 确定是否为真结节（阈值0.5）
            is_true_nodule = nodule_prob > 0.5
            
            # 小结节加权处理
            if candidate.is_small:
                # 对小结节使用更宽松的阈值
                is_true_nodule = nodule_prob > 0.3
                small_count += 1
            
            if not is_true_nodule:
                continue
            
            # 分割结果
            seg_prob = seg_probs[i, 0].cpu().numpy()
            avg_seg_prob = float(np.mean(seg_prob))
            
            # 回归结果（边界框精修）
            reg = reg_logits[i].cpu().numpy()
            
            # 综合置信度
            # 小结节给予更高权重
            base_confidence = nodule_prob * 0.7 + avg_seg_prob * 0.3
            
            if candidate.is_small:
                # 小结节置信度加成
                confidence = min(1.0, base_confidence * self.config.small_object_weight)
            else:
                confidence = base_confidence
            
            # 计算恶性风险（简化）
            malignancy_prob = self._calculate_malignancy_risk(
                candidate.diameter_mm,
                confidence,
                candidate.is_small
            )
            
            detection = {
                'id': candidate.id,
                'center': {
                    'x': float(candidate.center[2]),
                    'y': float(candidate.center[1]),
                    'z': float(candidate.center[0])
                },
                'diameter_mm': round(candidate.diameter_mm, 2),
                'volume_voxels': candidate.volume_voxels,
                'confidence': round(confidence, 4),
                'stage1_confidence': round(candidate.confidence, 4),
                'is_small_nodule': candidate.is_small,
                'nodule_probability': round(nodule_prob, 4),
                'false_positive_probability': round(fp_prob, 4),
                'segmentation_confidence': round(avg_seg_prob, 4),
                'malignancy_probability': round(malignancy_prob['probability'], 4),
                'malignancy_risk': malignancy_prob['risk_level'],
                'regression_refinement': reg.tolist(),
                'weight_applied': self.config.small_object_weight if candidate.is_small else 1.0,
            }
            
            detections.append(detection)
        
        # 更新统计
        self._stats['stage2_inferences'] += 1
        self._stats['small_nodules_detected'] += small_count
        
        # 按置信度排序
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return detections, elapsed_ms
    
    def _calculate_malignancy_risk(
        self,
        diameter_mm: float,
        confidence: float,
        is_small: bool
    ) -> Dict[str, Any]:
        """计算恶性风险"""
        # 基础风险（基于大小）
        if diameter_mm < 3:
            base_risk = 0.01
            risk_level = 'very_low'
        elif diameter_mm < 6:
            base_risk = 0.05
            risk_level = 'low'
        elif diameter_mm < 8:
            base_risk = 0.20
            risk_level = 'medium'
        else:
            base_risk = 0.50
            risk_level = 'high'
        
        # 结合模型置信度
        final_prob = base_risk * 0.6 + confidence * 0.4
        
        # 小结节特殊处理 - 即使小结节也可能是恶性的
        if is_small and confidence > 0.7:
            final_prob = min(1.0, final_prob * 1.5)
            if final_prob > 0.3:
                risk_level = 'medium'
        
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
            'probability': final_prob,
            'risk_level': risk_level
        }
    
    def detect(
        self,
        image: np.ndarray,
        spacing: Optional[Tuple[float, float, float]] = None,
        use_sliding_window: bool = True
    ) -> TwoStageDetectionResult:
        """
        运行完整的两级检测
        
        Args:
            image: CT图像 (D, H, W)，HU值
            spacing: 图像spacing (z, y, x)
            use_sliding_window: 是否使用滑动窗口
        
        Returns:
            检测结果
        """
        total_start = time.time()
        
        if spacing is not None:
            self.spacing = spacing
            self.candidate_extractor.spacing = spacing
        
        # ========== 第一阶段：快速筛选 ==========
        probability_map, candidates, stage1_time = self._run_stage1(
            image, use_sliding_window
        )
        
        print(f"第一阶段完成: {len(candidates)} 个候选区域, 耗时: {stage1_time:.2f}ms")
        
        # ========== 第二阶段：精细识别 ==========
        detections, stage2_time = self._run_stage2(image, candidates)
        
        print(f"第二阶段完成: {len(detections)} 个检测结果, 耗时: {stage2_time:.2f}ms")
        
        # ========== 最终结果整理 ==========
        # 统计
        small_count = sum(1 for d in detections if d['is_small_nodule'])
        medium_count = sum(1 for d in detections if not d['is_small_nodule'] and d['diameter_mm'] < 10)
        large_count = len(detections) - small_count - medium_count
        
        # 最终结节列表（添加更多信息）
        final_nodules = []
        for i, det in enumerate(detections):
            nodule = {
                **det,
                'id': i + 1,  # 重新编号
                'features': {
                    'diameter_category': 'small' if det['is_small_nodule'] else 
                                        ('medium' if det['diameter_mm'] < 10 else 'large'),
                    'weight_applied': det.get('weight_applied', 1.0),
                }
            }
            final_nodules.append(nodule)
        
        total_time = (time.time() - total_start) * 1000
        
        print(f"\n检测完成: 总耗时 {total_time:.2f}ms")
        print(f"  小结节 (<{self.config.small_nodule_threshold}mm): {small_count} 个")
        print(f"  中结节 (6-10mm): {medium_count} 个")
        print(f"  大结节 (>10mm): {large_count} 个")
        
        return TwoStageDetectionResult(
            success=True,
            stage1_candidates=candidates,
            stage1_time_ms=stage1_time,
            stage2_detections=detections,
            stage2_time_ms=stage2_time,
            final_nodules=final_nodules,
            total_time_ms=total_time,
            small_nodules_count=small_count,
            medium_nodules_count=medium_count,
            large_nodules_count=large_count
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            'device': self.device,
            'config': {
                'fast_threshold': self.config.fast_threshold,
                'small_nodule_threshold': self.config.small_nodule_threshold,
                'small_object_weight': self.config.small_object_weight,
            }
        }


# 便捷函数
def create_two_stage_detector(
    device: str = None,
    small_weight: float = 3.0,
    fast_threshold: float = 0.1,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> TwoStageNoduleDetector:
    """创建两级检测器"""
    config = DetectionConfig(
        fast_threshold=fast_threshold,
        small_object_weight=small_weight
    )
    
    detector = TwoStageNoduleDetector(
        config=config,
        device=device,
        spacing=spacing
    )
    
    return detector


# 示例用法
if __name__ == "__main__":
    print("两级肺结节检测器示例")
    print("=" * 60)
    
    # 创建检测器
    print("\n创建两级检测器...")
    detector = create_two_stage_detector(
        device='cuda' if torch.cuda.is_available() else 'cpu',
        small_weight=3.0,
        fast_threshold=0.1
    )
    
    print(f"设备: {detector.device}")
    print(f"小结节权重: {detector.config.small_object_weight}")
    print(f"快速筛选阈值: {detector.config.fast_threshold}")
    
    # 创建模拟数据
    print("\n创建模拟CT数据...")
    np.random.seed(42)
    
    image_shape = (128, 256, 256)
    image = np.random.normal(-1000, 500, image_shape).astype(np.int16)
    
    # 添加一些模拟结节（包括小结节）
    nodules_info = []
    for i in range(5):
        z = np.random.randint(32, 96)
        y = np.random.randint(64, 192)
        x = np.random.randint(64, 192)
        
        # 小结节（3-6mm）
        if i < 3:
            radius = np.random.randint(2, 4)  # 4-8mm直径（物理单位约2-4mm）
            is_small = True
        else:
            radius = np.random.randint(4, 8)
            is_small = False
        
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
        
        nodules_info.append({
            'center': (z, y, x),
            'radius': radius,
            'is_small': is_small
        })
    
    print(f"模拟结节: {len(nodules_info)} 个")
    print(f"  小结节: {sum(1 for n in nodules_info if n['is_small'])} 个")
    print(f"  大结节: {sum(1 for n in nodules_info if not n['is_small'])} 个")
    
    # 运行检测
    print("\n运行两级检测...")
    result = detector.detect(
        image=image,
        spacing=(1.0, 0.7, 0.7),
        use_sliding_window=True
    )
    
    if result.success:
        print(f"\n检测结果:")
        print(f"  第一阶段候选: {len(result.stage1_candidates)} 个")
        print(f"  第二阶段检测: {len(result.stage2_detections)} 个")
        print(f"  最终结节: {len(result.final_nodules)} 个")
        
        print(f"\n耗时统计:")
        print(f"  第一阶段: {result.stage1_time_ms:.2f}ms")
        print(f"  第二阶段: {result.stage2_time_ms:.2f}ms")
        print(f"  总计: {result.total_time_ms:.2f}ms")
        
        if result.final_nodules:
            print(f"\n检测到的结节详情 (前5个):")
            for i, nodule in enumerate(result.final_nodules[:5]):
                print(f"  结节 {nodule['id']}:")
                print(f"    直径: {nodule['diameter_mm']:.1f}mm")
                print(f"    置信度: {nodule['confidence']:.2%}")
                print(f"    恶性概率: {nodule['malignancy_probability']:.2%}")
                print(f"    风险等级: {nodule['malignancy_risk']}")
                print(f"    小结节: {'是' if nodule['is_small_nodule'] else '否'}")
                if nodule['is_small_nodule']:
                    print(f"    应用权重: {nodule.get('weight_applied', 1.0)}x")
    
    # 显示统计
    print(f"\n{'='*60}")
    print(f"检测器统计")
    print(f"{'='*60}")
    stats = detector.get_stats()
    print(f"推理次数: {stats['stage1_inferences']}")
    print(f"总候选数: {stats['total_candidates']}")
    print(f"小结节检测数: {stats['small_nodules_detected']}")
