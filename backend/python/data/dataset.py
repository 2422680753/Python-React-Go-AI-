import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Callable
import pydicom
import SimpleITK as sitk
import scipy.ndimage as ndi
from pathlib import Path
import glob


class NoduleDataset(Dataset):
    """
    肺结节检测数据集
    支持CT图像和掩码的加载、预处理和增强
    """
    
    def __init__(
        self,
        data_dir: str,
        transform: Optional[Callable] = None,
        patch_size: Tuple[int] = (128, 128, 128),
        target_spacing: Tuple[float] = (1.0, 1.0, 1.0),
        mode: str = 'train',
        augment: bool = True
    ):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.patch_size = patch_size
        self.target_spacing = target_spacing
        self.mode = mode
        self.augment = augment
        
        # 查找数据文件
        self.image_paths = []
        self.mask_paths = []
        self._scan_data_dir()
        
        print(f"加载了 {len(self.image_paths)} 个样本")
    
    def _scan_data_dir(self):
        """扫描数据目录，查找CT图像和掩码文件"""
        # 支持多种数据格式
        # 1. 目录结构：images/ 和 masks/ 子目录
        images_dir = self.data_dir / 'images'
        masks_dir = self.data_dir / 'masks'
        
        if images_dir.exists() and masks_dir.exists():
            # 获取所有图像文件
            image_files = sorted(glob.glob(str(images_dir / '*.nii.gz')))
            image_files += sorted(glob.glob(str(images_dir / '*.nii')))
            image_files += sorted(glob.glob(str(images_dir / '*.mhd')))
            
            for img_path in image_files:
                img_name = os.path.basename(img_path)
                # 尝试查找对应的掩码文件
                mask_candidates = [
                    masks_dir / img_name,
                    masks_dir / img_name.replace('.nii', '_mask.nii'),
                    masks_dir / img_name.replace('.nii.gz', '_mask.nii.gz'),
                    masks_dir / img_name.replace('.mhd', '_mask.mhd'),
                ]
                
                for mask_path in mask_candidates:
                    if mask_path.exists():
                        self.image_paths.append(img_path)
                        self.mask_paths.append(str(mask_path))
                        break
        else:
            # 2. 直接在数据目录中查找
            image_files = sorted(glob.glob(str(self.data_dir / '**' / '*image*.nii*'), recursive=True))
            image_files += sorted(glob.glob(str(self.data_dir / '**' / '*_ct.nii*'), recursive=True))
            
            for img_path in image_files:
                # 尝试查找对应的掩码
                mask_path = img_path.replace('image', 'mask').replace('_ct', '_mask')
                if os.path.exists(mask_path):
                    self.image_paths.append(img_path)
                    self.mask_paths.append(mask_path)
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]
        
        # 加载图像和掩码
        image, spacing = self._load_image(image_path)
        mask = self._load_mask(mask_path)
        
        # 重采样到目标间距
        image, mask = self._resample(image, mask, spacing)
        
        # 标准化HU值
        image = self._normalize_hu(image)
        
        # 训练时使用采样，验证时使用中心裁剪
        if self.mode == 'train':
            image, mask = self._random_patch(image, mask)
            if self.augment:
                image, mask = self._augment(image, mask)
        else:
            image, mask = self._center_patch(image, mask)
        
        # 转换为tensor
        image_tensor = torch.from_numpy(image).float().unsqueeze(0)
        mask_tensor = torch.from_numpy(mask).long()
        
        sample = {
            'image': image_tensor,
            'mask': mask_tensor,
            'image_path': image_path,
            'mask_path': mask_path
        }
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample
    
    def _load_image(self, path: str) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        """加载CT图像"""
        if path.endswith('.dcm') or os.path.isdir(path):
            # DICOM格式
            if os.path.isdir(path):
                reader = sitk.ImageSeriesReader()
                dicom_names = reader.GetGDCMSeriesFileNames(path)
                reader.SetFileNames(dicom_names)
                image = reader.Execute()
            else:
                image = sitk.ReadImage(path)
            
            array = sitk.GetArrayFromImage(image)
            spacing = image.GetSpacing()[::-1]  # 从[x,y,z]转换为[z,y,x]
            return array.astype(np.float32), spacing
        else:
            # NIfTI或其他格式
            image = sitk.ReadImage(path)
            array = sitk.GetArrayFromImage(image)
            spacing = image.GetSpacing()[::-1]
            return array.astype(np.float32), spacing
    
    def _load_mask(self, path: str) -> np.ndarray:
        """加载掩码"""
        mask = sitk.ReadImage(path)
        array = sitk.GetArrayFromImage(mask)
        # 确保掩码是二进制的
        array = (array > 0).astype(np.int64)
        return array
    
    def _resample(
        self, 
        image: np.ndarray, 
        mask: np.ndarray, 
        original_spacing: Tuple[float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """重采样到目标间距"""
        if np.allclose(original_spacing, self.target_spacing, atol=1e-3):
            return image, mask
        
        resize_factor = np.array(original_spacing) / np.array(self.target_spacing)
        
        # 重采样图像（使用三次插值）
        image_resampled = ndi.zoom(image, resize_factor, order=3)
        
        # 重采样掩码（使用最近邻插值）
        mask_resampled = ndi.zoom(mask, resize_factor, order=0)
        
        return image_resampled, mask_resampled
    
    def _normalize_hu(self, image: np.ndarray) -> np.ndarray:
        """标准化HU值"""
        # 截断到常用范围
        image = np.clip(image, -1000, 400)
        # 归一化到[0, 1]
        image = (image + 1000) / 1400
        return image.astype(np.float32)
    
    def _random_patch(
        self, 
        image: np.ndarray, 
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """随机采样patch，优先包含结节"""
        d, h, w = image.shape
        pd, ph, pw = self.patch_size
        
        # 检查是否有结节
        has_nodule = np.any(mask > 0)
        
        if has_nodule and np.random.random() < 0.8:  # 80%概率采样包含结节的区域
            # 找到所有结节位置
            nodule_indices = np.where(mask > 0)
            
            # 随机选择一个结节点
            idx = np.random.randint(len(nodule_indices[0]))
            center_z = nodule_indices[0][idx]
            center_y = nodule_indices[1][idx]
            center_x = nodule_indices[2][idx]
            
            # 添加随机偏移
            offset_z = np.random.randint(-pd // 4, pd // 4)
            offset_y = np.random.randint(-ph // 4, ph // 4)
            offset_x = np.random.randint(-pw // 4, pw // 4)
            
            center_z = int(np.clip(center_z + offset_z, pd // 2, d - pd // 2))
            center_y = int(np.clip(center_y + offset_y, ph // 2, h - ph // 2))
            center_x = int(np.clip(center_x + offset_x, pw // 2, w - pw // 2))
        else:
            # 随机采样
            center_z = np.random.randint(pd // 2, d - pd // 2 + 1)
            center_y = np.random.randint(ph // 2, h - ph // 2 + 1)
            center_x = np.random.randint(pw // 2, w - pw // 2 + 1)
        
        # 计算patch边界
        z_start = center_z - pd // 2
        z_end = z_start + pd
        y_start = center_y - ph // 2
        y_end = y_start + ph
        x_start = center_x - pw // 2
        x_end = x_start + pw
        
        image_patch = image[z_start:z_end, y_start:y_end, x_start:x_end]
        mask_patch = mask[z_start:z_end, y_start:y_end, x_start:x_end]
        
        return image_patch, mask_patch
    
    def _center_patch(
        self, 
        image: np.ndarray, 
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """中心裁剪"""
        d, h, w = image.shape
        pd, ph, pw = self.patch_size
        
        # 计算中心
        z_start = max(0, (d - pd) // 2)
        y_start = max(0, (h - ph) // 2)
        x_start = max(0, (w - pw) // 2)
        
        z_end = min(z_start + pd, d)
        y_end = min(y_start + ph, h)
        x_end = min(x_start + pw, w)
        
        # 如果需要填充
        image_patch = np.zeros(self.patch_size, dtype=image.dtype)
        mask_patch = np.zeros(self.patch_size, dtype=mask.dtype)
        
        image_patch[:z_end-z_start, :y_end-y_start, :x_end-x_start] = \
            image[z_start:z_end, y_start:y_end, x_start:x_end]
        mask_patch[:z_end-z_start, :y_end-y_start, :x_end-x_start] = \
            mask[z_start:z_end, y_start:y_end, x_start:x_end]
        
        return image_patch, mask_patch
    
    def _augment(
        self, 
        image: np.ndarray, 
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """数据增强"""
        # 随机翻转
        if np.random.random() < 0.5:
            image = np.flip(image, axis=2).copy()
            mask = np.flip(mask, axis=2).copy()
        
        # 随机旋转（小角度）
        if np.random.random() < 0.3:
            angle = np.random.uniform(-15, 15)
            # 在xy平面旋转
            image = ndi.rotate(image, angle, axes=(1, 2), reshape=False, order=3)
            mask = ndi.rotate(mask, angle, axes=(1, 2), reshape=False, order=0)
        
        # 随机缩放
        if np.random.random() < 0.3:
            scale_factor = np.random.uniform(0.9, 1.1)
            if scale_factor != 1.0:
                image = ndi.zoom(image, scale_factor, order=3)
                mask = ndi.zoom(mask, scale_factor, order=0)
                
                # 填充或裁剪到原始大小
                target_shape = self.patch_size
                if image.shape != target_shape:
                    image = self._resize_or_pad(image, target_shape)
                    mask = self._resize_or_pad(mask, target_shape, is_mask=True)
        
        # 随机对比度调整
        if np.random.random() < 0.3:
            gamma = np.random.uniform(0.8, 1.2)
            image = np.power(image, gamma)
        
        # 随机噪声
        if np.random.random() < 0.2:
            noise = np.random.normal(0, 0.01, image.shape)
            image = np.clip(image + noise, 0, 1)
        
        return image, mask
    
    def _resize_or_pad(
        self, 
        array: np.ndarray, 
        target_shape: Tuple[int], 
        is_mask: bool = False
    ) -> np.ndarray:
        """调整数组大小或填充"""
        order = 0 if is_mask else 3
        
        # 如果太大，裁剪
        slices = []
        for i in range(3):
            if array.shape[i] > target_shape[i]:
                start = (array.shape[i] - target_shape[i]) // 2
                slices.append(slice(start, start + target_shape[i]))
            else:
                slices.append(slice(None))
        
        array = array[tuple(slices)]
        
        # 如果太小，填充
        if array.shape != target_shape:
            padding = []
            for i in range(3):
                diff = target_shape[i] - array.shape[i]
                padding.append((diff // 2, diff - diff // 2))
            
            array = np.pad(array, padding, mode='constant')
        
        return array


def get_train_val_loaders(
    data_dir: str,
    batch_size: int = 2,
    val_split: float = 0.2,
    seed: int = 42,
    num_workers: int = 4,
    patch_size: Tuple[int] = (128, 128, 128),
    target_spacing: Tuple[float] = (1.0, 1.0, 1.0)
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练和验证数据加载器
    """
    from torch.utils.data import random_split
    
    # 创建完整数据集
    full_dataset = NoduleDataset(
        data_dir=data_dir,
        patch_size=patch_size,
        target_spacing=target_spacing,
        mode='train'
    )
    
    # 划分训练集和验证集
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], generator=generator
    )
    
    # 调整验证集模式
    train_dataset.dataset.mode = 'train'
    train_dataset.dataset.augment = True
    
    # 为验证集创建独立的dataset（避免修改共享的dataset）
    val_dataset = NoduleDataset(
        data_dir=data_dir,
        patch_size=patch_size,
        target_spacing=target_spacing,
        mode='val',
        augment=False
    )
    
    # 使用相同的划分
    indices = list(range(len(full_dataset)))
    np.random.seed(seed)
    np.random.shuffle(indices)
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]
    
    from torch.utils.data import Subset
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(val_dataset, val_indices)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader
