import os
import torch
import numpy as np
import torch.nn.functional as F
from joblib import Parallel, delayed
from SSL_utils import (
    compute_confidence_mass_from_kl_list,
    compute_superpixel_features,
    extract_gt_dist,
    infer_unlabelled_superpixels,
    make_supervision_mask,
)

def save_mask_and_label(pth, m, y_hat,  save_root, label_temporal_momentum):
    pat_id, slice_id = pth.split('/')[-2:]
    m_pth = f'{save_root}/{pat_id}/m_{slice_id}'
    y_pth = m_pth.replace(f'/m_{slice_id}', f'/y_{slice_id}')
    
    if os.path.exists(m_pth):
        m_prev = np.load(m_pth)
        m = m_prev * label_temporal_momentum + (1 - label_temporal_momentum) * m
    np.save(m_pth, m)

    if os.path.exists(y_pth):
        y_prev = np.load(y_pth, allow_pickle=False)
        y_hat = y_prev * label_temporal_momentum + (1 - label_temporal_momentum) * y_hat
    np.save(y_pth, y_hat)

    return 0


@torch.no_grad()
def generate_pseudo_labels(
    model,
    loader,
    latent_rep,
    device,
    device1,
    num_classes,
    save_root,
    label_temporal_momentum=0.5,
    latent_key='feat',
    buffere_size_by_batch = 5,
    n_jobs=16
):
    model.eval()

    m_save_cache = []
    yHat_save_cache= []
    pth_save_cache = []

    for idx, (img, sparse, spx, img_pths) in enumerate(loader):
        img = img.to(device, non_blocking=True)
        sparse = sparse.to(device1, non_blocking=True)

        # Forward pass
        out = model(img)
        latent = latent_rep[latent_key]

        valid = (sparse > 0).any(dim=1).unsqueeze(1).to(device1)
        spx = (spx.to(device1, non_blocking=True) - 1).clamp(min=0)

        # Build ground truth index list
        gt_idx_list = [_spx[_valid.squeeze()].unique().cpu() for _spx, _valid in zip(spx, valid)]

        # Feature extraction and pseudo-label inference
        mu_list, var_list, spx_prob = compute_superpixel_features(out, latent, spx, img.shape, device1)
        gt_mu, gt_var, gt_prob = extract_gt_dist(mu_list, var_list, spx_prob, gt_idx_list, num_classes, device1)

        cross_kl_list, yhat_spx_list, unLab_id_list = infer_unlabelled_superpixels(
            mu_list, var_list, spx_prob, gt_idx_list, gt_mu, gt_var, gt_prob, device1
        )

        conf_list = compute_confidence_mass_from_kl_list(cross_kl_list)
        M, Y_hat = make_supervision_mask(yhat_spx_list, conf_list, spx, gt_idx_list, device1)

        # Combine with existing sparse labels
        Y_hat_refined = torch.where(valid.permute(0,2,3,1),\
                                    sparse.permute(0,2,3,1),\
                                    Y_hat)
        
        m_save_cache.append(M.to('cpu', non_blocking=True))
        yHat_save_cache.append(Y_hat_refined.to('cpu',non_blocking=True))
        pth_save_cache.extend(img_pths)

        if ((idx+1)%buffere_size_by_batch == 0) or (idx == len(loader)-1):
            torch.cuda.synchronize()
            M = torch.cat(m_save_cache).numpy()
            Y_hat = torch.cat(yHat_save_cache).numpy()
            
            results = Parallel(n_jobs=n_jobs)(
                delayed(save_mask_and_label)(pth, m, y_hat, save_root, label_temporal_momentum) for pth, m, y_hat in zip(pth_save_cache, M, Y_hat)
            )
            m_save_cache = []
            yHat_save_cache = []
            pth_save_cache = []

