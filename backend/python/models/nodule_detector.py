import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import UNet
from monai.networks.layers import Norm, Act
import numpy as np
from typing import Tuple, List, Optional


class NoduleAttentionModule(nn.Module):
    """
    结节注意力模块，增强模型对小尺寸结节的检测能力
    """
    
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels * 2, in_channels // 8, kernel_size=1, bias=False),
            nn.BatchNorm3d(in_channels // 8),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // 8, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel attention
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        channel_att = self.sigmoid(avg_out + max_out)
        channel_att = channel_att.view(x.size(0), x.size(1), 1, 1, 1)
        
        # Spatial attention
        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = torch.cat([avg_spatial, max_spatial], dim=1)
        spatial_att = self.conv(spatial_att)
        
        # Combined attention
        out = x * channel_att * spatial_att
        return out


class MultiScaleNoduleDetector(nn.Module):
    """
    多尺度肺结节检测模型，基于3D U-Net架构
    包含多尺度特征融合和注意力机制，提高小结节检测敏感度
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 2,
        feature_channels: Tuple[int] = (16, 32, 64, 128, 256),
        dropout: float = 0.2,
        use_attention: bool = True
    ):
        super().__init__()
        
        self.use_attention = use_attention
        
        # 基础3D U-Net
        self.unet = UNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=feature_channels,
            strides=(2, 2, 2, 2),
            num_res_units=2,
            norm=Norm.BATCH,
            act=Act.LEAKYRELU,
            dropout=dropout
        )
        
        # 注意力模块
        if self.use_attention:
            self.attention_modules = nn.ModuleList([
                NoduleAttentionModule(ch) for ch in feature_channels[:-1]
            ])
        
        # 多尺度检测头
        self.multi_scale_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(ch, ch // 2, kernel_size=1, bias=False),
                nn.BatchNorm3d(ch // 2),
                nn.ReLU(inplace=True),
                nn.Conv3d(ch // 2, out_channels, kernel_size=1)
            ) for ch in feature_channels[:-1]
        ])
        
        # 分类头（用于结节/非结节分类）
        self.classification_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(feature_channels[-1], 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
        # 边界框回归头（用于结节定位）
        self.bbox_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(feature_channels[-1], 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 6)  # [cx, cy, cz, dx, dy, dz] for 3D bbox
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> dict:
        # 获取U-Net的中间特征
        features = []
        current = x
        
        # 编码路径
        for i, (conv, down) in enumerate(zip(self.unet.model[0].conv_layers, 
                                               self.unet.model[0].down_layers)):
            current = conv(current)
            features.append(current)
            if i < len(self.unet.model[0].down_layers):
                current = down(current)
        
        # 应用注意力模块
        if self.use_attention:
            features = [
                att_feat if i < len(self.attention_modules) else feat
                for i, (feat, att_feat) in enumerate(zip(features, 
                                                           [att(f) for f, att in zip(features, self.attention_modules)]))
            ]
        
        # 解码路径（简化版）
        decoded_features = []
        current = features[-1]
        
        # 边界框和分类预测
        cls_pred = self.classification_head(features[-1])
        bbox_pred = self.bbox_head(features[-1])
        
        # 多尺度预测
        multi_scale_preds = []
        for i, (feat, head) in enumerate(zip(features[:-1], self.multi_scale_heads)):
            pred = head(feat)
            # 上采样到输入分辨率
            scale_factor = 2 ** (len(features) - i - 1)
            if scale_factor > 1:
                pred = F.interpolate(pred, scale_factor=scale_factor, mode='trilinear', align_corners=False)
            multi_scale_preds.append(pred)
        
        # 最终分割预测
        final_pred = self.unet(x)
        
        # 融合多尺度预测
        fused_pred = torch.sum(torch.stack(multi_scale_preds), dim=0) / len(multi_scale_preds)
        fused_pred = (fused_pred + final_pred) / 2
        
        return {
            'seg': final_pred,
            'fused_seg': fused_pred,
            'multi_scale_preds': multi_scale_preds,
            'cls': cls_pred,
            'bbox': bbox_pred
        }


class NoduleInferenceEngine:
    """
    肺结节检测推理引擎
    优化推理速度，确保3秒内完成检测
    """
    
    def __init__(
        self,
        model: MultiScaleNoduleDetector,
        device: str = 'cuda',
        target_spacing: Tuple[float] = (1.0, 1.0, 1.0),
        patch_size: Tuple[int] = (128, 128, 128),
        overlap: float = 0.25
    ):
        self.model = model
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.target_spacing = target_spacing
        self.patch_size = patch_size
        self.overlap = overlap
        
        # 预热模型（优化推理速度）
        self._warmup()
    
    def _warmup(self):
        """预热模型，避免首次推理延迟"""
        with torch.no_grad():
            dummy_input = torch.randn(1, 1, *self.patch_size).to(self.device)
            for _ in range(3):
                _ = self.model(dummy_input)
    
    @torch.no_grad()
    def infer(self, image: np.ndarray, spacing: Tuple[float]) -> dict:
        """
        执行推理检测
        
        Args:
            image: 3D CT图像 [D, H, W]
            spacing: 原始图像间距 [z, y, x]
        
        Returns:
            dict: 包含分割结果、检测到的结节列表等
        """
        import time
        start_time = time.time()
        
        # 预处理
        preprocessed = self._preprocess(image, spacing)
        preprocess_time = time.time() - start_time
        
        # 滑动窗口推理
        infer_start = time.time()
        seg_result = self._sliding_window_infer(preprocessed)
        infer_time = time.time() - infer_start
        
        # 后处理
        post_start = time.time()
        results = self._postprocess(seg_result)
        post_time = time.time() - post_start
        
        total_time = time.time() - start_time
        
        # 性能监控
        print(f"推理总耗时: {total_time:.3f}秒")
        print(f"  预处理: {preprocess_time:.3f}秒")
        print(f"  推理: {infer_time:.3f}秒")
        print(f"  后处理: {post_time:.3f}秒")
        
        return {
            'segmentation': seg_result,
            'nodules': results['nodules'],
            'performance': {
                'total_time': total_time,
                'preprocess_time': preprocess_time,
                'infer_time': infer_time,
                'post_time': post_time
            }
        }
    
    def _preprocess(self, image: np.ndarray, spacing: Tuple[float]) -> torch.Tensor:
        """图像预处理"""
        import scipy.ndimage as ndi
        
        # 归一化HU值 (-1000 to 400)
        image = np.clip(image, -1000, 400)
        image = (image + 1000) / 1400
        
        # 重采样到目标间距
        resize_factor = np.array(spacing) / np.array(self.target_spacing)
        new_shape = np.round(image.shape * resize_factor).astype(int)
        
        if not np.array_equal(image.shape, new_shape):
            image = ndi.zoom(image, resize_factor, order=3)
        
        # 转换为tensor
        image = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
        return image.to(self.device)
    
    def _sliding_window_infer(self, image: torch.Tensor) -> np.ndarray:
        """滑动窗口推理"""
        import numpy as np
        
        _, _, d, h, w = image.shape
        patch_d, patch_h, patch_w = self.patch_size
        
        # 计算步长
        stride_d = int(patch_d * (1 - self.overlap))
        stride_h = int(patch_h * (1 - self.overlap))
        stride_w = int(patch_w * (1 - self.overlap))
        
        # 生成预测图
        output = torch.zeros(1, 2, d, h, w).to(self.device)
        count = torch.zeros(1, 2, d, h, w).to(self.device)
        
        # 滑动窗口
        for z in range(0, max(1, d - patch_d + stride_d), stride_d):
            for y in range(0, max(1, h - patch_h + stride_h), stride_h):
                for x in range(0, max(1, w - patch_w + stride_w), stride_w):
                    z_end = min(z + patch_d, d)
                    y_end = min(y + patch_h, h)
                    x_end = min(x + patch_w, w)
                    
                    z_start = max(0, z_end - patch_d)
                    y_start = max(0, y_end - patch_h)
                    x_start = max(0, x_end - patch_w)
                    
                    patch = image[:, :, z_start:z_end, y_start:y_end, x_start:x_end]
                    
                    # 处理边界情况
                    if patch.shape[2:] != self.patch_size:
                        pad_d = patch_d - patch.shape[2]
                        pad_h = patch_h - patch.shape[3]
                        pad_w = patch_w - patch.shape[4]
                        
                        padding = (0, pad_w, 0, pad_h, 0, pad_d)
                        patch = F.pad(patch, padding, mode='constant', value=0)
                    
                    # 推理
                    result = self.model(patch)
                    seg = result['fused_seg']
                    
                    # 移除padding（如果有）
                    if patch.shape[2:] != self.patch_size:
                        seg = seg[:, :, :patch.shape[2], :patch.shape[3], :patch.shape[4]]
                    
                    # 添加到输出
                    output[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += seg
                    count[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += 1
        
        # 平均
        output = output / (count + 1e-8)
        
        # 获取正类概率
        probs = torch.softmax(output, dim=1)[:, 1, :, :, :]
        
        return probs.cpu().numpy()[0]
    
    def _postprocess(self, seg_result: np.ndarray) -> dict:
        """后处理：提取结节信息"""
        from skimage.measure import label, regionprops
        from skimage.morphology import remove_small_objects
        
        # 阈值化
        binary = seg_result > 0.5
        
        # 移除小物体（小于3mm^3）
        min_volume = int(27 / np.prod(self.target_spacing))  # 3mm^3
        binary = remove_small_objects(binary, min_size=min_volume)
        
        # 连通区域分析
        labeled = label(binary)
        regions = regionprops(labeled, intensity_image=seg_result)
        
        nodules = []
        for region in regions:
            # 计算结节属性
            center = region.centroid
            bbox = region.bbox  # (minz, miny, minx, maxz, maxy, maxx)
            volume = region.area * np.prod(self.target_spacing)
            max_prob = region.max_intensity
            mean_prob = region.mean_intensity
            
            # 计算直径（假设球形）
            diameter = (6 * volume / np.pi) ** (1/3)
            
            nodule = {
                'id': len(nodules) + 1,
                'center': {
                    'z': float(center[0] * self.target_spacing[0]),
                    'y': float(center[1] * self.target_spacing[1]),
                    'x': float(center[2] * self.target_spacing[2])
                },
                'bbox': {
                    'z_min': float(bbox[0] * self.target_spacing[0]),
                    'y_min': float(bbox[1] * self.target_spacing[1]),
                    'x_min': float(bbox[2] * self.target_spacing[2]),
                    'z_max': float(bbox[3] * self.target_spacing[0]),
                    'y_max': float(bbox[4] * self.target_spacing[1]),
                    'x_max': float(bbox[5] * self.target_spacing[2])
                },
                'volume_mm3': float(volume),
                'diameter_mm': float(diameter),
                'max_confidence': float(max_prob),
                'mean_confidence': float(mean_prob),
                'malignancy_risk': self._calculate_malignancy_risk(diameter, max_prob)
            }
            nodules.append(nodule)
        
        # 按置信度排序
        nodules.sort(key=lambda x: x['max_confidence'], reverse=True)
        
        return {'nodules': nodules}
    
    def _calculate_malignancy_risk(self, diameter: float, confidence: float) -> str:
        """
        基于简单规则计算恶性风险
        实际应用中需要更复杂的模型
        """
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
