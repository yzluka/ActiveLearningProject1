import torch
import torch.nn as nn
import torch.nn.functional as F

class SuperpixelHeadVectorized(nn.Module):
    """
    Vectorized superpixel head (no Python loops).
    Padding is inferred from the spx map via per-segment counts.
    """
    def __init__(self, in_ch: int, num_classes: int, S_max: int | None = None):
        super().__init__()
        self.cls = nn.Linear(in_ch, num_classes, bias=True)
        self.S_max = S_max  # if None, S is inferred per batch from spx.max()+1

    def forward(
        self,
        feat: torch.Tensor,       # [B, C, H, W]
        spx:  torch.Tensor,       # [B, H, W] (ids 0..S_i-1, not necessarily dense)
        mask: torch.Tensor | None = None  # [B,1,H,W] weights (optional)
    ):
        B, C, H, W = feat.shape
        N = H * W
        ids = spx.view(B, N).long()                  # [B, N]

        # Decide S (shared within batch). If S_max is given, clamp to it.
        if self.S_max is None:
            S = int(ids.max().item()) + 1
        else:
            S = self.S_max
            ids = ids.clamp_max(S - 1)

        feat_f = feat.view(B, C, N)                  # [B, C, N]

        # Weights for ROI masking / soft inclusion
        if mask is None:
            w = torch.ones(B, 1, N, device=feat.device, dtype=feat.dtype)   # [B,1,N]
            feat_w = feat_f
        else:
            w = mask.view(B, 1, N).to(feat.dtype)                            # [B,1,N]
            feat_w = feat_f * w

        # ---- Vectorized scatter sums & counts over superpixels ----
        seg_feat = torch.zeros(B, C, S, device=feat.device, dtype=feat.dtype)  # [B,C,S]
        seg_cnt  = torch.zeros(B, 1, S, device=feat.device, dtype=feat.dtype)  # [B,1,S]

        idx_expand = ids.unsqueeze(1).expand(-1, C, -1)   # [B,C,N]
        seg_feat.scatter_add_(2, idx_expand, feat_w)      # Σ features into bins
        seg_cnt.scatter_add_(2, ids.unsqueeze(1), w)      # Σ weights into bins

        # Mean features per superpixel
        seg_feat = seg_feat / seg_cnt.clamp_min(1e-6)     # [B,C,S]

        # ---- Classify superpixels ----
        seg_logits = self.cls(seg_feat.transpose(1, 2)).transpose(1, 2)  # [B,num_cls,S]

        # ---- Inferred padding mask (True = real / has pixels after masking) ----
        seg_valid = (seg_cnt.squeeze(1) > 0)              # [B, S] bool

        # ---- Broadcast logits back to pixels (for dense mask supervision) ----
        pix_logits = seg_logits.gather(2, ids.unsqueeze(1).expand(-1, seg_logits.size(1), -1))  # [B,num_cls,N]
        pix_logits = pix_logits.view(B, -1, H, W)         # [B,num_cls,H,W]

        return seg_logits, pix_logits, seg_valid
