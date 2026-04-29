import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import UNet, AttentionUnet
from monai.networks.layers import Norm, Act, Conv
from typing import Tuple, List, Optional
import numpy as np


class SEBlock3D(nn.Module):
    """
    3D Squeeze-and-Excitation 注意力模块
    通过全局平均池化学习通道间的依赖关系
    """
    
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _, _ = x.size()
        
        # 两种池化策略
        y_avg = self.avg_pool(x).view(b, c)
        y_max = self.max_pool(x).view(b, c)
        
        y_avg = self.fc(y_avg)
        y_max = self.fc(y_max)
        
        y = y_avg + y_max
        y = self.sigmoid(y).view(b, c, 1, 1, 1)
        
        return x * y


class ChannelAttention3D(nn.Module):
    """
    3D通道注意力模块
    """
    
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        
        self.shared_mlp = nn.Sequential(
            nn.Conv3d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // reduction, in_channels, kernel_size=1, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        
        channel_att = self.sigmoid(avg_out + max_out)
        return x * channel_att


class SpatialAttention3D(nn.Module):
    """
    3D空间注意力模块
    """
    
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        
        padding = (kernel_size - 1) // 2
        
        self.conv = nn.Sequential(
            nn.Conv3d(2, 1, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm3d(1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 在通道维度进行平均和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        spatial_att = self.conv(spatial_input)
        
        return x * spatial_att


class CBAM3D(nn.Module):
    """
    3D CBAM (Convolutional Block Attention Module)
    结合通道注意力和空间注意力
    """
    
    def __init__(self, in_channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        
        self.channel_att = ChannelAttention3D(in_channels, reduction)
        self.spatial_att = SpatialAttention3D(kernel_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 先应用通道注意力，再应用空间注意力
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


class ASPP3D(nn.Module):
    """
    3D Atrous Spatial Pyramid Pooling (空洞空间金字塔池化)
    用于多尺度特征提取，捕获不同大小的结节
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilations: Tuple[int] = (1, 2, 4, 8)
    ):
        super().__init__()
        
        self.dilations = dilations
        
        # 1x1 卷积
        self.conv_1x1 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 空洞卷积分支
        self.atrous_convs = nn.ModuleList()
        for dilation in dilations[1:]:  # 跳过dilation=1，由1x1处理
            self.atrous_convs.append(nn.Sequential(
                nn.Conv3d(
                    in_channels, out_channels, 
                    kernel_size=3, padding=dilation, 
                    dilation=dilation, bias=False
                ),
                nn.BatchNorm3d(out_channels),
                nn.ReLU(inplace=True)
            ))
        
        # 全局平均池化分支
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 最终融合卷积
        total_channels = out_channels * (len(dilations) + 1)  # +1 for global pool
        self.fusion_conv = nn.Sequential(
            nn.Conv3d(total_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout3d(0.1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        
        # 1x1 卷积
        outputs.append(self.conv_1x1(x))
        
        # 空洞卷积
        for atrous_conv in self.atrous_convs:
            outputs.append(atrous_conv(x))
        
        # 全局池化 - 需要上采样到输入大小
        global_features = self.global_pool(x)
        global_features = F.interpolate(
            global_features, size=x.shape[2:], 
            mode='trilinear', align_corners=False
        )
        outputs.append(global_features)
        
        # 特征融合
        x = torch.cat(outputs, dim=1)
        x = self.fusion_conv(x)
        
        return x


class FeaturePyramidNetwork3D(nn.Module):
    """
    3D特征金字塔网络 (FPN)
    自顶向下的特征融合，增强多尺度检测能力
    """
    
    def __init__(
        self,
        in_channels_list: Tuple[int] = (16, 32, 64, 128, 256),
        out_channels: int = 128
    ):
        super().__init__()
        
        self.in_channels_list = in_channels_list
        
        # 自顶向下的横向连接（1x1卷积）
        self.lateral_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.lateral_convs.append(nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm3d(out_channels),
                nn.ReLU(inplace=True)
            ))
        
        # 自顶向下的特征融合卷积
        self.fpn_convs = nn.ModuleList()
        for _ in in_channels_list:
            self.fpn_convs.append(nn.Sequential(
                nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(out_channels),
                nn.ReLU(inplace=True)
            ))
        
        # 注意力模块
        self.attention_modules = nn.ModuleList([
            CBAM3D(out_channels, reduction=8) for _ in in_channels_list
        ])
    
    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            features: 从底层到顶层的特征列表 [P0, P1, P2, P3, P4]
                      P0分辨率最高，P4分辨率最低
        Returns:
            FPN特征列表，从高层到底层
        """
        # 构建横向连接
        laterals = [
            lateral_conv(feature) 
            for lateral_conv, feature in zip(self.lateral_convs, features)
        ]
        
        # 自顶向下的特征融合
        # 从最低分辨率（顶层）开始，逐步上采样融合
        fpn_features = [laterals[-1]]  # 最高层
        
        # 从顶层向底层融合
        for i in range(len(laterals) - 2, -1, -1):
            # 上采样高层特征
            top_feature = F.interpolate(
                fpn_features[-1], size=laterals[i].shape[2:],
                mode='trilinear', align_corners=False
            )
            # 横向连接 + 上采样特征
            fused = laterals[i] + top_feature
            fpn_features.append(fused)
        
        # 反转，使得索引0对应最高分辨率
        fpn_features = fpn_features[::-1]
        
        # 应用最终的FPN卷积和注意力
        results = []
        for i, (fpn_conv, attn, feature) in enumerate(zip(self.fpn_convs, self.attention_modules, fpn_features)):
            feature = fpn_conv(feature)
            feature = attn(feature)
            results.append(feature)
        
        return results


class PathAggregationNetwork3D(nn.Module):
    """
    3D路径聚合网络 (PANet)
    结合自顶向下和自底向上的特征融合
    进一步增强不同尺度特征的信息流动
    """
    
    def __init__(
        self,
        in_channels: int = 128,
        num_levels: int = 5
    ):
        super().__init__()
        
        self.num_levels = num_levels
        
        # 自底向上的融合卷积
        self.bottom_up_convs = nn.ModuleList()
        for _ in range(num_levels - 1):
            self.bottom_up_convs.append(nn.Sequential(
                nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(in_channels),
                nn.ReLU(inplace=True)
            ))
        
        # 最终融合卷积
        self.final_convs = nn.ModuleList()
        for _ in range(num_levels):
            self.final_convs.append(nn.Sequential(
                nn.Conv3d(in_channels * 2, in_channels, kernel_size=1, bias=False),
                nn.BatchNorm3d(in_channels),
                nn.ReLU(inplace=True)
            ))
        
        # 注意力模块
        self.attention_modules = nn.ModuleList([
            SEBlock3D(in_channels, reduction=8) for _ in range(num_levels)
        ])
    
    def forward(self, fpn_features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            fpn_features: FPN输出的特征列表，从高分辨率到低分辨率
        Returns:
            PANet增强后的特征列表
        """
        # 自底向上的特征融合
        pan_features = fpn_features.copy()
        
        for i in range(len(self.bottom_up_convs)):
            # 从底层向高层传递特征
            bottom_feature = self.bottom_up_convs[i](pan_features[i])
            # 与高层特征融合
            pan_features[i + 1] = pan_features[i + 1] + bottom_feature
        
        # 最终特征增强
        results = []
        for i, (final_conv, attn, feature) in enumerate(zip(self.final_convs, self.attention_modules, pan_features)):
            # 这里简化实现，实际PANet还有更多融合步骤
            feature = attn(feature)
            results.append(feature)
        
        return results


class FalsePositiveSuppressionHead(nn.Module):
    """
    假阳性抑制头
    通过分类器进一步区分真假阳性结节
    """
    
    def __init__(
        self,
        in_channels: int = 128,
        hidden_channels: int = 256,
        num_classes: int = 2
    ):
        super().__init__()
        
        self.feature_extractor = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels // 2, num_classes),
        )
        
        # 辅助回归头，用于结节属性预测
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels // 2, 6),  # 结节中心和尺寸
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: 特征图 [B, C, D, H, W]
        Returns:
            cls: 分类输出 [B, 2]
            reg: 回归输出 [B, 6]
        """
        features = self.feature_extractor(x)
        cls = self.classifier(features)
        reg = self.regressor(features)
        
        return cls, reg


class EnhancedNoduleDetector(nn.Module):
    """
    增强版肺结节检测模型
    包含:
    1. 3D U-Net + ASPP 多尺度特征提取
    2. FPN + PANet 多尺度特征融合
    3. CBAM + SE 注意力机制
    4. 假阳性抑制头
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 2,
        feature_channels: Tuple[int] = (16, 32, 64, 128, 256),
        fpn_channels: int = 128,
        dropout: float = 0.2,
        use_attention: bool = True,
        use_aspp: bool = True,
        use_fpn: bool = True,
        use_pan: bool = True
    ):
        super().__init__()
        
        self.use_attention = use_attention
        self.use_aspp = use_aspp
        self.use_fpn = use_fpn
        self.use_pan = use_pan
        
        # 基础3D U-Net编码器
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
        
        # ASPP模块（用于最低分辨率特征）
        if self.use_aspp:
            self.aspp = ASPP3D(
                in_channels=feature_channels[-1],
                out_channels=feature_channels[-1],
                dilations=(1, 2, 4, 8)
            )
        
        # FPN模块
        if self.use_fpn:
            self.fpn = FeaturePyramidNetwork3D(
                in_channels_list=feature_channels,
                out_channels=fpn_channels
            )
        
        # PANet模块
        if self.use_pan:
            self.pan = PathAggregationNetwork3D(
                in_channels=fpn_channels,
                num_levels=len(feature_channels)
            )
        
        # 多尺度检测头
        self.multi_scale_heads = nn.ModuleList()
        for i, _ in enumerate(feature_channels):
            in_ch = fpn_channels if use_fpn else feature_channels[i]
            self.multi_scale_heads.append(nn.Sequential(
                nn.Conv3d(in_ch, in_ch // 2, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(in_ch // 2),
                nn.ReLU(inplace=True),
                nn.Conv3d(in_ch // 2, out_channels, kernel_size=1)
            ))
        
        # 假阳性抑制头
        self.fps_head = FalsePositiveSuppressionHead(
            in_channels=fpn_channels if use_fpn else feature_channels[-1],
            hidden_channels=256
        )
        
        # 注意力模块
        if self.use_attention:
            self.attention_modules = nn.ModuleList([
                CBAM3D(ch, reduction=16) for ch in feature_channels
            ])
        
        # 分类头
        self.global_classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(fpn_channels if use_fpn else feature_channels[-1], 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
            nn.Sigmoid()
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
        """
        Args:
            x: 输入图像 [B, 1, D, H, W]
        Returns:
            dict: 包含各种输出的字典
        """
        # 提取U-Net中间特征
        features = []
        current = x
        
        # 编码路径
        for i, (conv, down) in enumerate(zip(self.unet.model[0].conv_layers, 
                                               self.unet.model[0].down_layers)):
            current = conv(current)
            
            # 应用注意力模块
            if self.use_attention and i < len(self.attention_modules):
                current = self.attention_modules[i](current)
            
            features.append(current)
            if i < len(self.unet.model[0].down_layers):
                current = down(current)
        
        # 对最低分辨率特征应用ASPP
        if self.use_aspp and len(features) > 0:
            features[-1] = self.aspp(features[-1])
        
        # FPN特征融合
        if self.use_fpn:
            fpn_features = self.fpn(features)
            
            # PANet增强
            if self.use_pan:
                pan_features = self.pan(fpn_features)
                fusion_features = pan_features
            else:
                fusion_features = fpn_features
        else:
            fusion_features = features
        
        # 多尺度预测
        multi_scale_preds = []
        for i, (feat, head) in enumerate(zip(fusion_features, self.multi_scale_heads)):
            pred = head(feat)
            # 上采样到输入分辨率
            scale_factor = 2 ** (len(fusion_features) - i - 1)
            if scale_factor > 1:
                pred = F.interpolate(pred, scale_factor=scale_factor, mode='trilinear', align_corners=False)
            multi_scale_preds.append(pred)
        
        # 最终分割预测
        final_pred = self.unet(x)
        
        # 融合多尺度预测
        if self.use_fpn:
            fused_pred = torch.sum(torch.stack(multi_scale_preds), dim=0) / len(multi_scale_preds)
            fused_pred = (fused_pred + final_pred) / 2
        else:
            fused_pred = final_pred
        
        # 全局分类
        global_cls = self.global_classifier(fusion_features[-1] if self.use_fpn else features[-1])
        
        # 假阳性抑制（可选，用于高置信度预测区域）
        # 这里简化实现，实际需要候选区域提取
        fps_cls, fps_reg = None, None
        if self.training:
            # 训练时使用假阳性抑制头
            fps_cls, fps_reg = self.fps_head(fusion_features[-1] if self.use_fpn else features[-1])
        
        return {
            'seg': final_pred,
            'fused_seg': fused_pred,
            'multi_scale_preds': multi_scale_preds,
            'global_cls': global_cls,
            'fps_cls': fps_cls,
            'fps_reg': fps_reg,
            'features': fusion_features,
        }


class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky Loss
    更好地处理类别不平衡，同时降低假阳性
    """
    
    def __init__(self, alpha: float = 0.7, beta: float = 0.3, gamma: float = 0.75, smooth: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [B, C, D, H, W]
            targets: [B, D, H, W]
        """
        probs = torch.softmax(inputs, dim=1)
        targets_one_hot = torch.zeros_like(probs)
        targets_one_hot.scatter_(1, targets.unsqueeze(1), 1)
        
        # 只关注阳性类
        tp = (probs * targets_one_hot).sum(dim=(2, 3, 4))
        fp = (probs * (1 - targets_one_hot)).sum(dim=(2, 3, 4))
        fn = ((1 - probs) * targets_one_hot).sum(dim=(2, 3, 4))
        
        # Tversky指数
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        
        # Focal Tversky Loss
        focal_tversky = (1 - tversky) ** self.gamma
        
        # 只返回阳性类的损失
        return focal_tversky[:, 1].mean()


class CombinedEnhancedLoss(nn.Module):
    """
    增强版组合损失函数
    特别优化降低假阳性率
    """
    
    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        focal_tversky_weight: float = 2.0,
        fps_weight: float = 1.0
    ):
        super().__init__()
        
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_tversky_weight = focal_tversky_weight
        self.fps_weight = fps_weight
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.focal_tversky_loss = FocalTverskyLoss(alpha=0.5, beta=0.5, gamma=0.75)
        
        # 更高权重惩罚假阳性的损失
        self.fp_focal_loss = FocalTverskyLoss(alpha=0.7, beta=0.3, gamma=1.0)
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor,
        fps_cls: Optional[torch.Tensor] = None,
        fps_targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            inputs: 分割预测
            targets: 分割标签
            fps_cls: 假阳性抑制分类器输出
            fps_targets: 假阳性抑制标签
        """
        loss_components = {}
        
        # 基础CE损失
        ce_loss = self.ce_loss(inputs, targets)
        loss_components['ce'] = ce_loss.item()
        
        # Focal Tversky损失（更好处理类别不平衡）
        ft_loss = self.focal_tversky_loss(inputs, targets)
        loss_components['focal_tversky'] = ft_loss.item()
        
        # 假阳性抑制损失（更高权重惩罚假阳性）
        fp_loss = self.fp_focal_loss(inputs, targets)
        loss_components['fp_suppression'] = fp_loss.item()
        
        # 假阳性分类损失
        fps_loss = torch.tensor(0.0, device=inputs.device)
        if fps_cls is not None and fps_targets is not None:
            fps_loss = self.ce_loss(fps_cls, fps_targets)
            loss_components['fps'] = fps_loss.item()
        
        # 总损失
        total_loss = (
            self.ce_weight * ce_loss +
            self.focal_tversky_weight * ft_loss +
            self.focal_tversky_weight * fp_loss +
            self.fps_weight * fps_loss
        )
        
        loss_components['total'] = total_loss.item()
        
        return total_loss, loss_components
