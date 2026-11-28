import os
import glob
import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A

class ChangeDetectionDataset(Dataset):
    """
    Custom PyTorch Dataset for Multimodal (EO-SAR) Binary Change Detection.
    Pre-event: 3-channel EO image (RGB)
    Post-event: 1-channel SAR image
    Target: Segmentation mask [0, 1, 2, 3] remapped to [0, 1]
    """
    def __init__(self, pre_dir, post_dir, target_dir, img_size=512, is_train=False):
        self.pre_files = sorted(glob.glob(os.path.join(pre_dir, "*.tif")))
        self.post_files = sorted(glob.glob(os.path.join(post_dir, "*.tif")))
        self.target_files = sorted(glob.glob(os.path.join(target_dir, "*.tif")))
        
        assert len(self.pre_files) == len(self.post_files) == len(self.target_files), \
            f"Mismatch in files count: Pre={len(self.pre_files)}, Post={len(self.post_files)}, Target={len(self.target_files)}"
            
        self.img_size = img_size
        self.is_train = is_train
        
        # Build Albumentations transforms
        transform_list = [A.Resize(height=self.img_size, width=self.img_size)]
        
        if self.is_train:
            transform_list.extend([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Transpose(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30, border_mode=0, p=0.5),
            ])
            
        # We specify additional_targets to apply identical spatial transforms to both pre and post images
        self.transform = A.Compose(transform_list, additional_targets={'post_image': 'image'})
        
    def __len__(self):
        return len(self.pre_files)
        
    def __getitem__(self, idx):
        # 1. Read files
        pre_img = tifffile.imread(self.pre_files[idx])    # shape: (1024, 1024, 3)
        post_img = tifffile.imread(self.post_files[idx])  # shape: (1024, 1024)
        target_img = tifffile.imread(self.target_files[idx])  # shape: (1024, 1024)
        
        # Ensure post_img is 3D (H, W, 1) for albumentations compatibility
        if len(post_img.shape) == 2:
            post_img = np.expand_dims(post_img, axis=-1)
            
        # 2. Remap labels: 
        # Original: 0 (Background) & 1 (Intact) -> 0 (No-change)
        # Original: 2 (Damaged) & 3 (Destroyed) -> 1 (Change)
        target_remapped = np.zeros_like(target_img, dtype=np.uint8)
        target_remapped[(target_img == 2) | (target_img == 3)] = 1
        
        # 3. Apply identical augmentations
        augmented = self.transform(image=pre_img, post_image=post_img, mask=target_remapped)
        pre_img = augmented['image']
        post_img = augmented['post_image']
        target_remapped = augmented['mask']
        
        # 4. Normalize and convert to PyTorch tensors
        # Pre-event: Convert RGB [0, 255] to float tensor [0.0, 1.0]
        pre_tensor = torch.from_numpy(pre_img).permute(2, 0, 1).float() / 255.0
        
        # Post-event: Convert SAR [0, 255] to float tensor [0.0, 1.0]
        post_tensor = torch.from_numpy(post_img).permute(2, 0, 1).float() / 255.0
        
        # Target mask: class indices [0, 1] as float for binary loss functions
        target_tensor = torch.from_numpy(target_remapped).float().unsqueeze(0)
        
        # Return as a clean dictionary of components
        return {
            'pre': pre_tensor,
            'post': post_tensor,
            'target': target_tensor
        }

def get_dataloader(pre_dir, post_dir, target_dir, img_size=512, batch_size=8, is_train=False, num_workers=4):
    """
    Creates and returns a PyTorch DataLoader for change detection.
    """
    dataset = ChangeDetectionDataset(
        pre_dir=pre_dir,
        post_dir=post_dir,
        target_dir=target_dir,
        img_size=img_size,
        is_train=is_train
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_train
    )
    
    return dataloader
