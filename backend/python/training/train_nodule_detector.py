import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.nodule_detector import MultiScaleNoduleDetector
from data.dataset import NoduleDataset, get_train_val_loaders
from utils.metrics import calculate_sensitivity, calculate_dice, calculate_iou
from utils.logger import setup_logger


class FocalLoss(nn.Module):
    """
    Focal Loss for dealing with class imbalance
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        
        # Focal loss
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation
    """
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # inputs: [B, C, D, H, W]
        # targets: [B, D, H, W]
        
        probs = torch.softmax(inputs, dim=1)
        targets_one_hot = torch.zeros_like(probs)
        targets_one_hot.scatter_(1, targets.unsqueeze(1), 1)
        
        intersection = (probs * targets_one_hot).sum(dim=(2, 3, 4))
        union = probs.sum(dim=(2, 3, 4)) + targets_one_hot.sum(dim=(2, 3, 4))
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        
        # 只关注结节类（索引为1）
        dice_positive = dice[:, 1]
        
        return 1 - dice_positive.mean()


class CombinedLoss(nn.Module):
    """
    组合损失函数：Focal Loss + Dice Loss
    优化检测敏感度
    """
    
    def __init__(self, focal_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.focal_loss = FocalLoss(alpha=0.75, gamma=2.0)  # 更高的alpha关注少数类
        self.dice_loss = DiceLoss()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        focal = self.focal_loss(inputs, targets)
        dice = self.dice_loss(inputs, targets)
        
        return self.focal_weight * focal + self.dice_weight * dice


class SensitivityOrientedTrainer:
    """
    敏感度导向的训练器
    主要优化目标：95%+的检测敏感度
    """
    
    def __init__(
        self,
        model: MultiScaleNoduleDetector,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        device: str = 'cuda'
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.model = self.model.to(self.device)
        
        # 损失函数
        self.criterion = CombinedLoss(
            focal_weight=config.get('focal_weight', 1.0),
            dice_weight=config.get('dice_weight', 1.0)
        )
        
        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 1e-5)
        )
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('epochs', 100),
            eta_min=config.get('min_lr', 1e-6)
        )
        
        # 混合精度训练
        self.use_amp = config.get('use_amp', True)
        self.scaler = GradScaler() if self.use_amp else None
        
        # 日志
        self.logger = setup_logger(
            name='training',
            log_file=os.path.join(config.get('save_dir', './checkpoints'), 'training.log')
        )
        
        # 训练状态
        self.best_sensitivity = 0.0
        self.best_epoch = 0
        
        # 创建保存目录
        os.makedirs(config.get('save_dir', './checkpoints'), exist_ok=True)
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        all_targets = []
        all_predictions = []
        
        num_batches = len(self.train_loader)
        
        for batch_idx, batch in enumerate(self.train_loader):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device).long()
            
            self.optimizer.zero_grad()
            
            # 前向传播（混合精度）
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs['fused_seg'], masks)
                    
                    # 多尺度监督
                    for pred in outputs['multi_scale_preds']:
                        loss += self.criterion(pred, masks) * 0.1
                
                # 反向传播
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs['fused_seg'], masks)
                
                for pred in outputs['multi_scale_preds']:
                    loss += self.criterion(pred, masks) * 0.1
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            total_loss += loss.item()
            
            # 收集预测用于计算指标
            with torch.no_grad():
                probs = torch.softmax(outputs['fused_seg'], dim=1)[:, 1]
                all_predictions.append(probs.cpu().numpy())
                all_targets.append((masks == 1).cpu().numpy().astype(np.float32))
            
            # 打印进度
            if (batch_idx + 1) % 10 == 0:
                self.logger.info(
                    f"Epoch [{epoch+1}/{self.config['epochs']}] "
                    f"Batch [{batch_idx+1}/{num_batches}] "
                    f"Loss: {loss.item():.4f}"
                )
        
        # 计算训练指标
        all_predictions = np.concatenate([p.flatten() for p in all_predictions])
        all_targets = np.concatenate([t.flatten() for t in all_targets])
        
        # 计算敏感度（阈值0.5）
        sensitivity = calculate_sensitivity(all_targets, all_predictions, threshold=0.5)
        dice = calculate_dice(all_targets, (all_predictions > 0.5).astype(np.float32))
        
        metrics = {
            'train_loss': total_loss / num_batches,
            'train_sensitivity': sensitivity,
            'train_dice': dice
        }
        
        self.logger.info(
            f"Epoch [{epoch+1}/{self.config['epochs']}] Training - "
            f"Loss: {metrics['train_loss']:.4f}, "
            f"Sensitivity: {metrics['train_sensitivity']:.4f}, "
            f"Dice: {metrics['train_dice']:.4f}"
        )
        
        return metrics
    
    def validate(self, epoch: int) -> Dict[str, float]:
        """验证"""
        self.model.eval()
        
        total_loss = 0.0
        all_targets = []
        all_predictions = []
        
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device).long()
                
                outputs = self.model(images)
                loss = self.criterion(outputs['fused_seg'], masks)
                
                total_loss += loss.item()
                
                probs = torch.softmax(outputs['fused_seg'], dim=1)[:, 1]
                all_predictions.append(probs.cpu().numpy())
                all_targets.append((masks == 1).cpu().numpy().astype(np.float32))
        
        # 计算验证指标
        all_predictions = np.concatenate([p.flatten() for p in all_predictions])
        all_targets = np.concatenate([t.flatten() for t in all_targets])
        
        # 计算多个阈值下的敏感度
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        sensitivity_dict = {}
        for th in thresholds:
            sensitivity_dict[f'val_sensitivity_{th}'] = calculate_sensitivity(
                all_targets, all_predictions, threshold=th
            )
        
        # 默认使用0.5阈值
        sensitivity = sensitivity_dict['val_sensitivity_0.5']
        dice = calculate_dice(all_targets, (all_predictions > 0.5).astype(np.float32))
        
        metrics = {
            'val_loss': total_loss / num_batches,
            'val_sensitivity': sensitivity,
            'val_dice': dice,
            **sensitivity_dict
        }
        
        self.logger.info(
            f"Epoch [{epoch+1}/{self.config['epochs']}] Validation - "
            f"Loss: {metrics['val_loss']:.4f}, "
            f"Sensitivity (0.5): {metrics['val_sensitivity']:.4f}, "
            f"Dice: {metrics['val_dice']:.4f}"
        )
        
        # 打印不同阈值的敏感度
        for th in thresholds:
            self.logger.info(
                f"  Threshold {th}: Sensitivity = {metrics[f'val_sensitivity_{th}']:.4f}"
            )
        
        return metrics
    
    def train(self):
        """完整训练流程"""
        self.logger.info("=" * 50)
        self.logger.info("开始训练...")
        self.logger.info(f"训练配置: {self.config}")
        self.logger.info(f"设备: {self.device}")
        self.logger.info("=" * 50)
        
        for epoch in range(self.config['epochs']):
            # 训练
            train_metrics = self.train_epoch(epoch)
            
            # 验证
            val_metrics = self.validate(epoch)
            
            # 更新学习率
            self.scheduler.step()
            
            # 检查是否是最佳模型（基于敏感度）
            current_sensitivity = val_metrics['val_sensitivity']
            if current_sensitivity > self.best_sensitivity:
                self.best_sensitivity = current_sensitivity
                self.best_epoch = epoch
                
                # 保存最佳模型
                self._save_checkpoint(epoch, is_best=True)
                
                self.logger.info(
                    f"*** 新的最佳模型! Epoch {epoch+1}, "
                    f"Sensitivity: {current_sensitivity:.4f} ***"
                )
            
            # 定期保存检查点
            if (epoch + 1) % self.config.get('save_interval', 10) == 0:
                self._save_checkpoint(epoch, is_best=False)
            
            # 早停检查
            if epoch - self.best_epoch > self.config.get('patience', 20):
                self.logger.info(f"早停! 已{self.config['patience']}个epoch无改进")
                break
            
            # 检查是否达到目标敏感度
            if current_sensitivity >= 0.95:
                self.logger.info(
                    f"*** 达到目标敏感度 (95%)! Epoch {epoch+1}, "
                    f"Sensitivity: {current_sensitivity:.4f} ***"
                )
        
        self.logger.info("=" * 50)
        self.logger.info("训练完成!")
        self.logger.info(
            f"最佳模型: Epoch {self.best_epoch+1}, "
            f"Sensitivity: {self.best_sensitivity:.4f}"
        )
        self.logger.info("=" * 50)
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_sensitivity': self.best_sensitivity,
            'config': self.config
        }
        
        if is_best:
            path = os.path.join(
                self.config.get('save_dir', './checkpoints'),
                'best_model.pth'
            )
        else:
            path = os.path.join(
                self.config.get('save_dir', './checkpoints'),
                f'checkpoint_epoch_{epoch+1}.pth'
            )
        
        torch.save(checkpoint, path)
        self.logger.info(f"模型已保存: {path}")


def main():
    parser = argparse.ArgumentParser(description='训练肺结节检测模型')
    parser.add_argument('--data_dir', type=str, required=True, help='数据目录')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='保存目录')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=2, help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='学习率')
    parser.add_argument('--device', type=str, default='cuda', help='设备 (cuda/cpu)')
    parser.add_argument('--use_amp', action='store_true', default=True, help='使用混合精度')
    parser.add_argument('--val_split', type=float, default=0.2, help='验证集比例')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # 配置
    config = {
        'data_dir': args.data_dir,
        'save_dir': args.save_dir,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'device': args.device,
        'use_amp': args.use_amp,
        'val_split': args.val_split,
        'seed': args.seed,
        'focal_weight': 1.5,  # 增加Focal Loss权重，提高对小结节的关注
        'dice_weight': 1.0,
        'weight_decay': 1e-5,
        'min_lr': 1e-6,
        'patience': 25,  # 早停耐心值
        'save_interval': 10
    }
    
    # 创建数据加载器
    print("加载数据...")
    train_loader, val_loader = get_train_val_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_split=args.val_split,
        seed=args.seed
    )
    
    print(f"训练集大小: {len(train_loader.dataset)}")
    print(f"验证集大小: {len(val_loader.dataset)}")
    
    # 创建模型
    print("创建模型...")
    model = MultiScaleNoduleDetector(
        in_channels=1,
        out_channels=2,
        feature_channels=(16, 32, 64, 128, 256),
        dropout=0.2,
        use_attention=True
    )
    
    # 打印模型参数量
    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {num_params:,}")
    
    # 创建训练器
    trainer = SensitivityOrientedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=args.device
    )
    
    # 开始训练
    trainer.train()


if __name__ == '__main__':
    main()
