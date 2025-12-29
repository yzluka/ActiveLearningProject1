import torch
def binary_dilation_shift(input_tensor, dilation_size):
    """
    Performs binary dilation on a 2D image using shift-and-max, with a square structuring element.

    Args:
        input_tensor (torch.Tensor): Input binary image tensor of shape (B, C, H, W)
        dilation_size (int): Size of square structuring element (must be odd)

    Returns:
        torch.Tensor: Dilated binary tensor of shape (B, C, H, W)
    """
    assert dilation_size % 2 == 1, "Dilation size must be odd"
    device = input_tensor.device
    center = dilation_size // 2

    output = torch.zeros_like(input_tensor)

    for dy in range(-center, center + 1):
        for dx in range(-center, center + 1):
            if abs(dy)+abs(dx) > center:
                continue
            # Pad and shift
            shifted = shift_tensor(input_tensor, dx, dy)
            output = torch.max(output, shifted)

    return output

def shift_tensor(x, dx, dy):
    """
    Shift a tensor by (dx, dy) with zero padding.
    """
    B, H, W = x.shape
    pad = (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0))  # (left, right, top, bottom)
    x_padded = torch.nn.functional.pad(x, pad, mode='constant', value=0)
    return x_padded[:, max(-dy, 0):H+max(-dy, 0), max(-dx, 0):W+max(-dx, 0)]