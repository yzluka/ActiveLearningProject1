import torch, copy
import ttach as tta
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Hook to apply dropout
def apply_dropout(module, input, output):
    """
    Hook function to apply dropout to the output of a layer.
    """
    return F.dropout(output, p=0.2, inplace=True)

def remove_all_hooks(model):
    for module in model.modules():
        if hasattr(module, "_forward_hooks"):
            module._forward_hooks.clear()
        if hasattr(module, "_backward_hooks"):
            module._backward_hooks.clear()

def add_dropout_hook(model, act_list=[nn.ReLU, nn.GELU]):
    for name, module in model.named_modules():
        if True in [isinstance(module, act_layer) for act_layer in act_list]:  # Add dropout after ReLU activations
            module.register_forward_hook(apply_dropout)
        

# TAAL: Test-Time Augmentation for Active Learning in Medical Image Segmentation
@torch.no_grad()
def TTA_uncertainty(model, dataloader, alpha=.75):
    model.eval()
    TTA_uncertainty_map = []
    for img_batch in dataloader:
        _output = []
    
        img_batch = img_batch.to('cuda',non_blocking=True)
        
        for augmentor in tta.aliases.d4_transform():  
            
            augmented_image = augmentor.augment_image(image)
            model_output = model(augmented_image+torch.randn_like(augment_image)*.05)
            deaug_output = augmentor.deaugment_mask(model_output)
            _output.append(deaug_output)
        
        output = torch.stack(_output, dim=1) #B,A,C,H,W
        prob = F.softmax(output, dim = 2)
        log_prob = F.log_softmax(output, dim = 2)
        
        average_prob = prob.mean(dim=1) #B,C,H,W
        
        neg_entropy_of_avg = (average_pred*torch.log(average_pred)).sum(dim=1) #B, H, W
        neg_average_entropy = (prob*log_prob).sum(dim=2).mean(dim=1) #B,H,W
        _TTA_uncertainty = (1-alpha)*neg_average_entropy - alpha*neg_entropy_of_avg
        TTA_uncertainty_map.append(_TTA_uncertainty.to('cpu', non_blocking=True))
    torch.cuda.synchronize()
    return torch.cat(TTA_uncertainty_map)

#model_need_to_be copied
@torch.no_grad()
def Dropout_uncertainty(model, dataloader, dropout_times, dropout_ratio):
    model.eval()
    add_dropout_hook(model)
    MC_uncertainty_map = []
    for img_batch in dataloader:
        _output = []
    
        img_batch = img_batch.to('cuda',non_blocking=True)
        for i in range(dropout_times)
            logit = model(img_batch)
            _output.append(model)
        
        output = torch.stack(_output, dim=1) #B,A,C,H,W
        prob = F.softmax(output, dim = 2)
        average_prob = prob.mean(dim=1) #B,C,H,W
        
        entropy = -torch.sum(average_prob * torch.log(average_prob + 1e-8), dim=1)  # B, H, W
        
        MC_uncertainty_map.append(entropy.to('cpu',non_blocking=True))
        
    remove_all_hooks(model)
    torch.cuda.synchronize()
    return torch.cat(MC_uncertainty_map)
    
# 2023 method
def stocastic_batch_sampling(uncertainty_map, batch_size):
    sample_ids = torch.randperm(len(uncertainty_map))
    batch_score = [uncertainty_map[sample_ids[i:i+batch_size]].mean().item() for i in range(0, len(sample_ids),batch_size)]
    max_batch_id = np.argmax(batch_score)
    start = max_batch_id*batch_size
    return sample_ids[start:start+batch_size]
    
    
    
    
    
            
    