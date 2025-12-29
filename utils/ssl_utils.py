import torch
import torch.nn.functional as F

def get_ssl_params(epoch):
    if epoch < 40:
        return 0.0, None  # Warm-up
    elif epoch < 120:
        w = (epoch - 40) / (120 - 40)
        return w * 0.5, 0.9 - 0.1 * w  # Ramp-up
    elif epoch < 280:
        return 0.5, 0.8  # Full SSL
    elif epoch < 320:
        return 0.2, 0.9  # Light pseudo-labeling
    else:
        return 0.0, None  # Final tune or early stop

def region_level_ssl_loss_dense(
    logits,
    superpixel_ids,
    superpixel_labels_map,
    confidence_thresh=0.8,
    pseudo_weight=0.5
):
    """
    Computes semi-supervised loss using superpixels with per-pixel labels.

    Args:
        logits: [B, C, H, W] - model outputs
        superpixel_ids: [B, H, W] - superpixel ID (0..K-1) per pixel
        superpixel_labels_map: [B, H, W] - class labels per pixel, -1 for unlabeled superpixels
        confidence_thresh: float - threshold for pseudo-labeling
        pseudo_weight: float - weight for pseudo-label loss

    Returns:
        total_loss, loss_supervised, loss_pseudo
    """
    B, C, H, W = logits.shape
    K = int(superpixel_ids.max().item()) + 1

    logits_flat = logits.permute(0, 2, 3, 1).reshape(B, H*W, C)  # [B, HW, C]
    probs_flat = F.softmax(logits_flat, dim=-1)                 # [B, HW, C]
    sp_ids_flat = superpixel_ids.view(B, -1)                    # [B, HW]
    label_map_flat = superpixel_labels_map.view(B, -1)          # [B, HW]

    # One-hot encode superpixel membership [B, K, HW]
    sp_one_hot = torch.zeros(B, K, H*W, device=logits.device)
    sp_one_hot.scatter_(1, sp_ids_flat.unsqueeze(1), 1.0)
    sp_counts = sp_one_hot.sum(dim=-1, keepdim=True) + 1e-6
    sp_mask = sp_one_hot / sp_counts                           # [B, K, HW]

    # Average probs per superpixel → [B, K, C]
    sp_probs = torch.matmul(sp_mask, probs_flat)

    # ===== Supervised labels from label map =====
    # Convert label map into superpixel-wise majority class (mode)
    label_map = label_map_flat.clone()                         # [B, HW]
    label_map[label_map == -1] = C  # Assign out-of-class label temporarily

    # Build label histogram per superpixel [B, K, C+1]
    label_hist = torch.zeros(B, K, C + 1, device=logits.device)
    for cls in range(C + 1):
        cls_mask = (label_map == cls).float()                  # [B, HW]
        label_hist[:, :, cls] = torch.matmul(sp_mask, cls_mask)

    sp_labels = label_hist[:, :, :-1].argmax(dim=-1)           # [B, K]
    sp_has_label = label_hist[:, :, :-1].sum(dim=-1) > 0       # mask valid superpixels

    # Supervised loss
    if sp_has_label.any():
        sup_indices = sp_has_label.nonzero(as_tuple=True)
        sup_preds = sp_probs[sup_indices]                      # [N, C]
        sup_targets = sp_labels[sup_indices]                   # [N]
        loss_supervised = F.cross_entropy(sup_preds, sup_targets)
    else:
        loss_supervised = torch.tensor(0.0, device=logits.device)

    # ===== Pseudo-labeling for unlabeled superpixels =====
    pseudo_mask = ~sp_has_label                                # [B, K]
    pseudo_probs = sp_probs[pseudo_mask]                       # [?, C]

    if pseudo_probs.numel() > 0:
        conf, pseudo_labels = pseudo_probs.max(dim=-1)
        confident_mask = conf > confidence_thresh
        if confident_mask.any():
            confident_preds = pseudo_probs[confident_mask]
            confident_targets = pseudo_labels[confident_mask]
            loss_pseudo = F.cross_entropy(confident_preds, confident_targets)
        else:
            loss_pseudo = torch.tensor(0.0, device=logits.device)
    else:
        loss_pseudo = torch.tensor(0.0, device=logits.device)

    # Combine losses
    total_loss = loss_supervised + pseudo_weight * loss_pseudo

    return total_loss, loss_supervised, loss_pseudo