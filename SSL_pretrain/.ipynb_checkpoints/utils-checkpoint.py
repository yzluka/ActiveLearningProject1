import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import albumentations as A
from skimage.morphology import remove_small_holes, label

def pad_tensor(x: torch.Tensor, N: int) -> torch.Tensor:
    """
    Zero-pads a tensor by N pixels on all sides.
    """
    return F.pad(x, (N, N, N, N), mode='constant', value=0)

def unpad_tensor(x: torch.Tensor, N: int) -> torch.Tensor:
    """
    Removes N pixels from each side of the tensor.
    """
    return x[..., N:-N, N:-N]

def min_max_norm(img):
    if img.max() == img.min():
        return img.clip(min=0,max=0)
    return (img-img.min())/(img.max()-img.min())

class ZNormalize(A.ImageOnlyTransform):
    def __init__(self, always_apply=False, p=1.0, eps=1e-5):
        super().__init__(always_apply, p)
        self.eps = eps

    def apply(self, img, **params):
        mean = img.mean()
        std = img.std()
        std = max(std, self.eps)  # Avoid divide-by-zero
        return (img - mean) / std


def rotate_batch(input_tensor: torch.Tensor, theta_deg: torch.Tensor) -> torch.Tensor:
    """
    Rotate a batch of images by specified angles.
    
    Args:
        input_tensor (torch.Tensor): shape (B, C, H, W)
        theta_deg (torch.Tensor): shape (B,), rotation angles in degrees
        
    Returns:
        torch.Tensor: Rotated tensor of shape (B, C, H, W)
    """
    B, C, H, W = input_tensor.shape
    theta_rad = torch.deg2rad(theta_deg).to(input_tensor.device)  # Convert to radians

    cos = torch.cos(theta_rad)
    sin = torch.sin(theta_rad)

    # Build affine matrices for each item in the batch
    # Shape: (B, 2, 3)
    affine_matrices = torch.zeros((B, 2, 3), device=input_tensor.device)
    affine_matrices[:, 0, 0] = cos
    affine_matrices[:, 0, 1] = -sin
    affine_matrices[:, 1, 0] = sin
    affine_matrices[:, 1, 1] = cos

    # Create affine grid
    grid = F.affine_grid(affine_matrices, input_tensor.size(), align_corners=False)

    # Apply grid sample
    rotated = F.grid_sample(input_tensor, grid, align_corners=False, padding_mode='zeros')

    return rotated

def filter_small_regions(spx_map, tr):
    if tr <=1:
        return spx_map
    
    vals, cnts = np.unique(spx_map, return_counts=True)
    temp = np.zeros_like(spx_map)
    for val in vals[cnts>tr]:
        temp +=  remove_small_holes(spx_map==val,area_threshold=tr).astype('int')*val
    spx_map_new = label(temp+1)
    return spx_map_new