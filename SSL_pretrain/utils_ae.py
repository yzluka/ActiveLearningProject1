import torch, cv2
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

def sobel_edge_magnitude_feat(feat, k=10):
    """
    Apply Sobel filter to multi-channel feature maps.
    Args:
        feat: Tensor of shape (B, C, H, W)
    Returns:
        edge magnitude map: Tensor of shape (B, 1, H, W)
    """
    B, C, H, W = feat.shape

    sobel_x = torch.tensor([[1, 0, -1],
                            [2, 0, -2],
                            [1, 0, -1]], dtype=feat.dtype, device=feat.device).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(2, 3)

    grad_x = F.conv2d(feat, sobel_x.expand(C, 1, 3, 3), padding=1, groups=C)
    grad_y = F.conv2d(feat, sobel_y.expand(C, 1, 3, 3), padding=1, groups=C)

    edge = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)  # (B, C, H, W)
    edge_topk_mean = torch.topk(edge, k, dim=1).values.mean(dim=1,keepdim=True)
    
    return edge_topk_mean

def preprocess_relu_l2norm_feature_batch(features_batch, target_size):
    """
    Efficiently preprocesses a batch of L2-normalized ReLU feature maps using F.interpolate.
    
    Args:
        features_batch (torch.Tensor): shape (B, C, H, W), values ≥ 0 (ReLU) and L2-normalized.
        target_size (tuple): (H_target, W_target)

    Returns:
        List[np.ndarray]: each item is (H_target, W_target, C), float32, clipped to [0, 1]
    """
    # Resize the whole batch with bilinear interpolation
    resized = F.interpolate(features_batch, size=target_size, mode="bilinear", align_corners=False)

    # Clamp to [0, 1] for Canny compatibility
    resized = resized.clamp(0.0, 1.0)

    # Convert each sample to (H, W, C) numpy array
    resized_np = resized.permute(0, 2, 3, 1).cpu().numpy()  # (B, H, W, C)
    return [resized_np[b] for b in range(resized_np.shape[0])]


def extract_l2norm_features(model, x, l2norm_type=None):
    """
    Extracts features after each L2Norm layer in the encoder during a forward pass.

    Args:
        model (nn.Module): Autoencoder or OptimizedModule instance.
        x (torch.Tensor): Input image tensor, shape (B, C, H, W).
        l2norm_type (type or None): The class type of L2Norm layer. If None, tries to infer from model.

    Returns:
        List[torch.Tensor]: List of feature maps from each L2Norm layer in encoder.
    """
    # Use _orig_mod if wrapped (e.g. OptimizedModule)
    encoder = model._orig_mod.encoder if hasattr(model, "_orig_mod") else model.encoder

    # Infer L2Norm type if not provided
    if l2norm_type is None:
        for m in encoder.modules():
            if m.__class__.__name__.lower() == "l2norm":
                l2norm_type = type(m)
                break
        if l2norm_type is None:
            raise ValueError("L2Norm layer not found or not defined in encoder.")

    # Collect L2Norm layers in order of appearance
    activations = {}
    handles = []
    layer_ids = []

    def get_hook(name):
        def hook(module, input, output):
            activations[name] = output
        return hook

    for i, (name, layer) in enumerate(encoder.named_modules()):
        if isinstance(layer, l2norm_type):
            hook_name = f"l2norm_{len(layer_ids)}"
            handle = layer.register_forward_hook(get_hook(hook_name))
            handles.append(handle)
            layer_ids.append(hook_name)

    # Forward pass
    _ = model(x)

    # Cleanup hooks
    for h in handles:
        h.remove()

    # Return feature maps in order
    return [activations[name] for name in layer_ids]
