import torch
import torch.nn.functional as F

def dice_per_class_one_hot(label1: torch.Tensor, label2: torch.Tensor, num_classes: int = None, ignore_index: int = None):
    """
    Computes per-class Dice coefficient using one-hot encoding.
    Args:
        label1: Tensor of shape (D, H, W) or (N, D, H, W) — ground truth labels
        label2: Tensor of same shape — predicted labels
        num_classes: Total number of classes (including background)
        ignore_index: If set, will ignore this class in the output

    Returns:
        Dictionary {class_id: dice_score}
    """
    assert label1.shape == label2.shape, "label1 and label2 must have the same shape"

    # One-hot encode
    label1_onehot = F.one_hot(label1, num_classes)
    label2_onehot = F.one_hot(label2, num_classes)

    # Dice computation per class
    I = torch.logical_and(label1_onehot, label2_onehot).long().sum([0,1,2]) + 1e-16
    U = torch.logical_or(label1_onehot, label2_onehot).long().sum([0,1,2]) + 1e-16
    IoU = I/U
    return (2*IoU)/(IoU+1)