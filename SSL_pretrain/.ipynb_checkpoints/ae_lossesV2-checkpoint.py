import torch
import torch.nn as nn
import torch.nn.functional as F


mse = nn.MSELoss()

def sobel_edge_magnitude_gray(img):
    # img: (B, 1, H, W), values in [0,1]
    sobel_x = torch.tensor([[1, 0, -1],
                            [2, 0, -2],
                            [1, 0, -1]], dtype=img.dtype, device=img.device).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(2, 3)

    grad_x = F.conv2d(img, sobel_x, padding=1)
    grad_y = F.conv2d(img, sobel_y, padding=1)
    return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)  # avoid sqrt(0)

def ae_diversity_loss(ae):
    losses = []
    
    for name, module in ae.encoder.named_modules():
        if isinstance(module, nn.Conv2d):
            normalized = F.normalize(module.weight.flatten(1), p=2, dim=1) 
            cosine_sim = normalized @ normalized.T
            losses.append(mse(cosine_sim, torch.eye(cosine_sim.size(0), device=normalized.device)))
    return torch.stack(losses).mean()


def edge_sparsity_loss(feat):
    """
    Channel-wise Sobel edge sparsity loss (TV-style).
    Args:
        feat: (B, C, H, W)
    Returns:
        Scalar edge loss
    """
    B, C, H, W = feat.shape
    device = feat.device
    sobel_x = torch.tensor([[-1., 0., 1.],
                            [-2., 0., 2.],
                            [-1., 0., 1.]], device=device).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(2, 3)
    sobel_x = sobel_x.repeat(C, 1, 1, 1)
    sobel_y = sobel_y.repeat(C, 1, 1, 1)
    grad_x = F.conv2d(feat, sobel_x, padding=1, groups=C)
    grad_y = F.conv2d(feat, sobel_y, padding=1, groups=C)
    grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)
    return grad_mag.mean()

def edge_composite_loss(feat, w_sparse=1.0, w_thin=1.0, w_cert=0.5, w_cont=1.0):
    """
    Structured Sobel edge loss.
    - Encourages sparsity, thinness, certainty, and continuity in edge structure.

    Args:
        feat (Tensor): (B, C, H, W)
    Returns:
        scalar structured loss
    """
    B, C, H, W = feat.shape
    device = feat.device

    # 1. Compute Sobel gradient magnitude
    sobel_x = torch.tensor([[-1., 0., 1.],
                            [-2., 0., 2.],
                            [-1., 0., 1.]], device=device).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(2, 3)
    sobel_x = sobel_x.repeat(C, 1, 1, 1)
    sobel_y = sobel_y.repeat(C, 1, 1, 1)

    grad_x = F.conv2d(feat, sobel_x, padding=1, groups=C)
    grad_y = F.conv2d(feat, sobel_y, padding=1, groups=C)
    grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)  # (B,C,H,W)

    # 2. Sparsity (original)
    sparse_loss = grad_mag.mean()

    # 3. Thinness (Laplacian on edge map)
    lap = torch.tensor([[0, 1, 0],
                        [1, -4, 1],
                        [0, 1, 0]], device=device, dtype=grad_mag.dtype).view(1, 1, 3, 3)
    lap = lap.repeat(C, 1, 1, 1)
    lap_resp = F.conv2d(grad_mag, lap, padding=1, groups=C)
    thinness_loss = lap_resp.abs().mean()

    # 4. Certainty (entropy of edge presence)
    p = grad_mag.clamp(1e-6, 1 - 1e-6)
    entropy = -p * torch.log(p) - (1 - p) * torch.log(1 - p)
    certainty_loss = entropy.mean()
    # 5. Continuity (differences with neighbors)
    shift_r = F.pad(grad_mag[:, :, :, 1:], (0, 1, 0, 0), mode='replicate')
    shift_d = F.pad(grad_mag[:, :, 1:, :], (0, 0, 0, 1), mode='replicate')
    continuity_loss = (grad_mag - shift_r).abs().mean() + (grad_mag - shift_d).abs().mean()

    # Combine
    total_loss = (
        w_sparse * sparse_loss +
        w_thin   * thinness_loss +
        w_cert   * certainty_loss +
        w_cont   * continuity_loss
    )

    return total_loss

def rep_diversity_loss_normalized(feat):
    """
    Feature diversity loss assuming channels are already L2-normalized.

    Args:
        feat: (B, C, H, W) — assumed normalized per-channel (e.g., via L2Norm)

    Returns:
        Scalar loss measuring channel redundancy.
    """
    B, C, H, W = feat.shape
    x = feat.view(B, C, -1)  # (B, C, H*W)

    # Cosine similarity between all channel pairs (assumes unit norm)
    norm = x.norm(p=2, dim=2)
    norm_product = torch.bmm(norm.unsqueeze(2), norm.unsqueeze(1)) + 1e-8
    dot = torch.bmm(x, x.transpose(1, 2))  # (B, C, C)
    sim = dot/norm_product
    # Ideally, sim ≈ Identity → orthogonal channels
    identity = torch.eye(C, device=feat.device).unsqueeze(0)  # (1, C, C)

    return F.l1_loss(sim, identity.expand_as(sim)) 

def local_intra_channel_std_loss(feat, patch_size=8):
    """
    Encourages spatial consistency within each channel (low intra-channel std).
    
    Args:
        feat (Tensor): shape (B, C, H, W)
        patch_size (int): patch size (e.g., 8)
    Returns:
        Scalar loss: mean std per patch per channel (we want to minimize this)
    """
    B, C, H, W = feat.shape

    # Unfold per channel
    patches = F.unfold(feat, kernel_size=patch_size, stride=patch_size)  # (B, C*patch_area, N)
    patch_area = patch_size * patch_size
    N = patches.shape[-1]

    patches = patches.view(B, C, patch_area, N)  # (B, C, patch_area, num_patches)

    # Std over each patch's spatial area, per channel
    intra_std = patches.std(dim=2)  # (B, C, num_patches)

    # Mean over all patches and channels
    return intra_std.mean()