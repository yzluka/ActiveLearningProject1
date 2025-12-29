import torch

def covariance_regularization_loss(F):
    """
    F: Tensor of shape (B, C, H, W)
    Returns: scalar loss penalizing off-diagonal covariance
    """
    B, C, H, W = F.shape
    N = H * W

    # Flatten spatial dimensions: (B, C, N)
    F_flat = F.view(B, C, -1)

    # Center features: subtract mean over spatial positions
    F_mean = F_flat.mean(dim=2, keepdim=True)  # (B, C, 1)
    F_centered = F_flat - F_mean  # (B, C, N)

    # Compute covariance matrices for each batch: (B, C, C)
    cov = torch.matmul(F_centered, F_centered.transpose(1, 2)) / N  # (B, C, C)

    # Zero-out diagonal to isolate off-diagonal terms
    diag = torch.diagonal(cov, dim1=-2, dim2=-1)
    cov_off_diag = cov - torch.diag_embed(diag)

    # Loss is mean squared off-diagonal elements
    return (cov_off_diag ** 2).mean()
