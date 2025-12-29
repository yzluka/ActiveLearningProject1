import os, cv2, torch
import numpy as np
from torch.nn.functional import one_hot

@torch.no_grad
def eval_loop(eval_loader, model_feat, model_clf, eval_slice_cnt, num_classes, device):
    
    _I, _U = [], []
    model_feat.eval()
    model_clf.eval()
    for img, msk, opt in eval_loader:
        img = img.to(device, non_blocking=True)        
        msk = msk.to(device, non_blocking=True)#.clip(max=num_classes-1)
        features = torch.nn.functional.normalize(model_feat(img), p=2, dim=1, eps=1e-8)
        pred = model_clf(features).argmax(dim=1)

        if opt.max() > 0:
            msk[opt] = 0
            pred[opt] = 0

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
