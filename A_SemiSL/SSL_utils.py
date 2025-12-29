import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List

@torch.no_grad()
def update_ema_model(student_model, teacher_model, ema_decay=0.999):
    for student_param, teacher_param in zip(student_model.parameters(), teacher_model.parameters()):
        teacher_param.data = ema_decay * teacher_param.data + (1. - ema_decay) * student_param.data.to(teacher_param.data.device)

@torch.no_grad()
def pairwise_diag_kl(mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """
    Computes KL[i‖j] for diagonal Gaussians (i < j).
    Returns: (N, N) with upper triangle filled, rest NaN
    """
    N, D = mu.shape
    i_idx, j_idx = torch.triu_indices(N, N, offset=1, device=mu.device)

    mu_i, mu_j = mu[i_idx], mu[j_idx]
    var_i, var_j = var[i_idx], var[j_idx]

    eps = 1e-8
    term1 = var_i / (var_j + eps)
    term2 = (mu_j - mu_i).pow(2) / (var_j + eps)
    term3 = torch.log(var_j + eps) - torch.log(var_i + eps)

    kl_vals = 0.5 * (term1 + term2 + term3 - 1).sum(dim=-1)

    kl = torch.full((N, N), float('nan'), device=mu.device)
    kl[i_idx, j_idx] = kl_vals
    return kl

@torch.no_grad()
def pairwise_diag_kl_cross(mu1: torch.Tensor, var1: torch.Tensor,
                           mu2: torch.Tensor, var2: torch.Tensor) -> torch.Tensor:
    """
    Computes KL divergence between all pairs of diagonal Gaussians:
    KL[mu1[i], var1[i] || mu2[j], var2[j]]
    
    Args:
        mu1: (N1, D)
        var1: (N1, D)
        mu2: (N2, D)
        var2: (N2, D)
    
    Returns:
        kl_matrix: (N1, N2)
    """
    eps = 1e-8

    # Reshape for broadcasting
    mu1 = mu1.unsqueeze(1)         # (N1, 1, D)
    mu2 = mu2.unsqueeze(0)         # (1, N2, D)
    var1 = var1.unsqueeze(1)       # (N1, 1, D)
    var2 = var2.unsqueeze(0)       # (1, N2, D)

    term1 = var1 / (var2 + eps)                         # (N1, N2, D)
    term2 = (mu2 - mu1).pow(2) / (var2 + eps)           # (N1, N2, D)
    term3 = torch.log(var2 + eps) - torch.log(var1 + eps)  # (N1, N2, D)

    kl = 0.5 * (term1 + term2 + term3 - 1).sum(dim=-1)  # (N1, N2)
    return kl
    
@torch.no_grad()
def average_predictions_per_superpixel(predictions, superpixels):
    """
    Computes average class predictions per superpixel.

    Args:
        predictions: (B, C, H, W) tensor - per-pixel class probabilities or logits
        superpixels: (B, H, W) tensor - superpixel IDs (int), assumed 0..N_i-1 per image

    Returns:
        spx_avg_preds: list of (C, M_i) tensors - average prediction per superpixel
                       for each image in batch
    """
    B, C, H, W = predictions.shape
    spx_avg_preds = []

    for b in range(B):
        pred = predictions[b].view(C, -1).T       # (H*W, C)
        sp = superpixels[b].view(-1)              # (H*W,)
        M = sp.max().item() + 1                   # number of superpixels in image b

        # One-hot encode superpixel IDs: (H*W, M)
        sp_one_hot = F.one_hot(sp, num_classes=M).float()  # (H*W, M)

        # Sum of predictions per superpixel: (M, C)
        sum_preds = sp_one_hot.T @ pred

        # Count pixels per superpixel: (M, 1)
        counts = sp_one_hot.sum(dim=0).unsqueeze(1) + 1e-6

        # Average predictions: (M, C)
        avg_preds = sum_preds / counts

        # Transpose to (C, M) as per your format
        spx_avg_preds.append(avg_preds.T)

    return spx_avg_preds
    
@torch.no_grad()
def superpixel_features_to_gaussians(features, superpixels):
    """
    Converts feature maps and superpixel maps into per-superpixel Gaussian stats (mean and variance).

    Args:
        features:    (B, C, H, W) tensor - feature activations
        superpixels: (B, H, W) tensor - superpixel IDs (int), assumed 0..N_i-1 per image

    Returns:
        mu_list:  list of (N_i, C) tensors - means per superpixel
        var_list: list of (N_i, C) tensors - variances per superpixel
        count_list: list of (N_i,) tensors - pixel counts per superpixel
    """
    B, C, H, W = features.shape
    mu_list = []
    var_list = []
    count_list = []

    for b in range(B):
        feat = features[b].view(C, -1).T         # (H*W, C)
        sp = superpixels[b].view(-1)             # (H*W,)
        N = sp.max().item() + 1                  # number of superpixels in image b

        # One-hot encode superpixel IDs: (H*W, N)
        sp_one_hot = F.one_hot(sp, num_classes=N).float()  # (H*W, N)

        # Sum of features per superpixel: (N, C)
        sum_feats = sp_one_hot.T @ feat

        # Count pixels per superpixel: (N, 1)
        counts = sp_one_hot.sum(dim=0).unsqueeze(1) + 1e-6  # avoid div by zero

        mu = sum_feats / counts  # (N, C)

        # Compute variance
        feat_sq = feat ** 2
        sum_feat_sq = sp_one_hot.T @ feat_sq
        var = sum_feat_sq / counts - mu ** 2  # (N, C)

        mu_list.append(mu)
        var_list.append(var)
        count_list.append(counts.squeeze(1))

    return mu_list, var_list, count_list

@torch.no_grad()
def kl_to_prob(kl_mat: torch.Tensor, quantile_lower = .05, quantile_upper=.5, dim=1,eps=1e-4):
    '''
    kl_mat: (N1, N1+N2) tensor: pairwise kl between un_spx and all_spx
    '''
    qlower = kl_mat.quantile(quantile_lower, dim=dim, keepdim=True)
    qupper = kl_mat.quantile(quantile_upper, dim=dim, keepdim=True)
    
    spread = qupper - qlower  # tight lower spread
    alpha = 1.0 / (spread + eps)
    
    affinity_mass = torch.softmax(-alpha*kl_mat, dim=dim)
    return affinity_mass

    
@torch.no_grad
def compute_confidence_mass_from_kl_list(
    kl_list: List[torch.Tensor],
    eps: float = 1e-6,
    z_clip: float = 20.0,
    target_min: float = 0.2  # Desired minimum of output range
) -> List[torch.Tensor]:
    """
    Computes confidence mass from a list of KL divergence matrices,
    using per-image log1p + quantile normalization and maps output into
    [target_min, 1.0] for interpretability.

    Args:
        kl_list: List of tensors, each of shape (M_i, N_gt_i)
        eps: Small constant for numerical stability
        z_clip: Max allowed z-score magnitude (for clipping)
        target_min: Minimum value to scale normalized confidence into

    Returns:
        List of tensors, each of shape (M_i,)
    """
    result = []

    for kl in kl_list:
        if kl.numel() == 0:
            result.append(torch.zeros(0, device=kl.device))
            continue

        # Sanitize KL
        kl = torch.nan_to_num(kl, nan=1e6, posinf=1e6, neginf=0.0)
        kl = torch.clamp(kl, min=0.0, max=1e6)

        # Z-score sim
        mean = kl.mean()
        std = kl.std() + eps
        kl_z = torch.clamp((kl - mean) / std, min=-z_clip, max=z_clip)

        sim = torch.exp(-kl_z)
        mass = sim.sum(dim=1)

        if mass.numel() == 0:
            result.append(torch.zeros(0, device=mass.device))
            continue

        mass = torch.log1p(mass)

        if mass.numel() < 2:
            norm_mass = torch.full_like(mass, fill_value=target_min)
        else:
            try:
                q_low, q_high = torch.quantile(mass, torch.tensor([0.01, 0.99], device=mass.device))
            except RuntimeError:
                q_low, q_high = mass.min(), mass.max()

            denom = (q_high - q_low).clamp(min=eps)
            raw_norm = (mass - q_low) / denom
            raw_norm = raw_norm.clamp(0.0, 1.0)

            # Scale into [target_min, 1.0]
            norm_mass = raw_norm * (1.0 - target_min) + target_min

        result.append(norm_mass)

    return result


@torch.no_grad()
def make_supervision_mask(yhat_spx_list,conf_list, spx, gt_idx_list, device):
    Y_hat = []
    M = []
    
    for b in range(len(spx)):
    
        spx_onehot = F.one_hot(spx[b]).float() # (H, W)
        num_spx = spx_onehot.shape[-1]
        _yhat_spx = yhat_spx_list[b].T     
        
        gt_idx = gt_idx_list[b]
        if num_spx!=len(gt_idx):
            num_cls = _yhat_spx.shape[1]
            unlabelled_mask = torch.ones(num_spx, dtype=torch.bool)
            unlabelled_mask[gt_idx]=False
    
            yhat_spx = torch.empty(num_spx,num_cls,device=device)
            yhat_spx[unlabelled_mask] = _yhat_spx
            yhat_spx[gt_idx] = torch.ones(1, num_cls,device=device)/num_cls
    
            conf = torch.empty(num_spx, device=device)
            conf[unlabelled_mask] = conf_list[b]
            conf[gt_idx]=1.
            m = torch.matmul(spx_onehot,conf[:,None]).squeeze()
    
        else:
            yhat_spx = _yhat_spx
            m = torch.ones_like(spx[b]).float()
            
        Y_hat.append(torch.matmul(spx_onehot,yhat_spx))
        M.append(m)
    Y_hat = torch.stack(Y_hat,dim=0)
    M = torch.stack(M,dim=0)
    return M, Y_hat

@torch.no_grad()
def compute_superpixel_features(out, latent, spx, img_shape, device1):
    spx_prob = average_predictions_per_superpixel(F.softmax(out, dim=1).to(device1), spx.to(device1))
    latent_large = F.interpolate(latent.cpu(), size=img_shape[-2:], mode='bilinear', align_corners=False)
    mu_list, var_list, count_list = superpixel_features_to_gaussians(latent_large.to(device1), spx.to(device1))
    return mu_list, var_list, spx_prob
    
@torch.no_grad()
def extract_gt_dist(mu_list, var_list, spx_prob, gt_idx_list, num_classes, device1):
    gt_mu_list, gt_var_list, gt_prob_list = [], [], []
    for mu, var, prob, gt_idx in zip(mu_list, var_list, spx_prob, gt_idx_list):
        gt_mu_list.append(mu[gt_idx])
        gt_var_list.append(var[gt_idx])
        gt_prob_list.append(prob[:, gt_idx])
    
    gt_mu_all = torch.cat(gt_mu_list).to(device1)
    gt_var_all = torch.cat(gt_var_list).to(device1)
    
    # We still do this so that it don't need to be fixed ahead of time
    gt_prob_all = F.one_hot(torch.cat(gt_prob_list, dim=1).argmax(dim=0), num_classes).to(device1)
    return gt_mu_all, gt_var_all, gt_prob_all


@torch.no_grad()
def infer_unlabelled_superpixels(mu_list, var_list, spx_prob, gt_idx_list, gt_mu_all, gt_var_all, gt_prob_all, device1):
    cross_kl_list, yhat_spx_list, unLab_id_list = [], [], []

    for mu, var, gt_idx, _spx_prob in zip(mu_list, var_list, gt_idx_list, spx_prob):
        unlabelled_mask = torch.ones(len(mu), dtype=torch.bool)
        unlabelled_mask[gt_idx] = False

        if unlabelled_mask.any():
            unLab_id_list.append(torch.arange(len(mu))[unlabelled_mask])
            mu_un, var_un = mu[unlabelled_mask], var[unlabelled_mask]

            inter = torch.nan_to_num(pairwise_diag_kl(mu_un, var_un), nan=0)
            inter = inter + inter.T
            intra = pairwise_diag_kl_cross(mu_un, var_un, gt_mu_all.to(device1), gt_var_all.to(device1))

            catted_kl = torch.cat([intra, inter], dim=1)
            if catted_kl.isnan().any():
                catted_kl[catted_kl.isnan()] = catted_kl[~catted_kl.isnan()].max()

            affinity = kl_to_prob(catted_kl, dim=1)

            yhat_spx = torch.matmul(
                affinity, 
                torch.cat([gt_prob_all.float(), _spx_prob[:, unlabelled_mask].T], dim=0)
            )

            if affinity.isnan().any():
                break

            cross_kl_list.append(intra)
            yhat_spx_list.append(yhat_spx.T)
        else:
            cross_kl_list.append(torch.zeros(0, len(gt_mu_all), device=device1))
            yhat_spx_list.append(_spx_prob)
        
    return cross_kl_list, yhat_spx_list, unLab_id_list