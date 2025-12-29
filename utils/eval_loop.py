import torch
import numpy as np
from torch.nn.functional import one_hot

@torch.no_grad
def eval_loop_pair(model, eval_loader, eval_slice_cnt, num_classes, device, img_preprocess = lambda x:x):
    _I, _U = [], []
    model.eval()
    for img, msk, in eval_loader:
        msk = msk.to(device, non_blocking=True).clip(max=num_classes-1)
        img = img.to(device)
        
        with torch.autocast(device_type='cuda'):
            pred_logit = model(img_preprocess(img))
            
        pred = pred_logit.argmax(dim=1)
        assert pred.shape == msk.shape and msk.shape==opt.shape

        msk_onehot =  one_hot(msk, num_classes)
        pred_onehot = one_hot(pred, num_classes)

        _I.append(torch.logical_and(msk_onehot, pred_onehot).sum(dim=[1,2]).to('cpu'))
        _U.append(torch.logical_or(msk_onehot, pred_onehot).sum(dim=[1,2]).to('cpu'))
    
    I_slice, U_slice = torch.cat(_I), torch.cat(_U)
    I_vol_sum, U_vol_sum = [], []
    sep_ids = [0]+np.cumsum(eval_slice_cnt).tolist()
    for start, end in zip(sep_ids[:-1], sep_ids[1:]):
        I_vol_sum.append(I_slice[start:end].sum(dim=0))
        U_vol_sum.append(U_slice[start:end].sum(dim=0))
        
    return torch.stack(I_vol_sum).double(), torch.stack(U_vol_sum).double()


@torch.no_grad
def eval_loop_triplet(model, eval_loader, eval_slice_cnt, num_classes, device, img_preprocess = lambda x:x, is_tuple = False):
    _I, _U = [], []
    model.eval()
    for img, msk, opt in eval_loader:
        msk = msk.to(device, non_blocking=True).clip(max=num_classes-1)
        opt = opt.to(device, non_blocking=True)
        img = img.to(device)
        
        with torch.autocast(device_type='cuda'):
            pred_logit = model(img_preprocess(img))
        
        if is_tuple:
            pred_logit=pred_logit[0]
            
        pred = pred_logit.argmax(dim=1)  
        assert pred.shape == msk.shape and msk.shape==opt.shape

        msk_onehot =  one_hot(msk, num_classes)
        opt_onehot =  one_hot(opt, num_classes)
        pred_onehot = one_hot(pred, num_classes)

        opt_onehot[...,0]= opt_onehot[...,1:].amax(dim=-1)
        msk_onehot[opt_onehot>0]=0
        pred_onehot[opt_onehot>0]=0

        _I.append(torch.logical_and(msk_onehot, pred_onehot).sum(dim=[1,2]).to('cpu'))
        _U.append(torch.logical_or(msk_onehot, pred_onehot).sum(dim=[1,2]).to('cpu'))
    
    I_slice, U_slice = torch.cat(_I), torch.cat(_U)
    I_vol_sum, U_vol_sum = [], []
    sep_ids = [0]+np.cumsum(eval_slice_cnt).tolist()
    for start, end in zip(sep_ids[:-1], sep_ids[1:]):
        I_vol_sum.append(I_slice[start:end].sum(dim=0))
        U_vol_sum.append(U_slice[start:end].sum(dim=0))
        
    return torch.stack(I_vol_sum).double(), torch.stack(U_vol_sum).double()

