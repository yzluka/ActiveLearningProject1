import argparse
import torch, os, sys
sys.path.append('../')
import numpy as np
import random, cv2
from glob import glob
import albumentations as A
from albumentations.pytorch import ToTensorV2
from datasets.npyDataset_noMask import Dataset_2D_img_msk_opt_triplet
from torch.utils.data import DataLoader
from utils.miscellaneous import generate_random_sequence
from collections import Counter
from datasets.npyDataset import FullySupervisedDataset2D_MultiChannel
from torch.utils.data import WeightedRandomSampler
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW, SGD
from monai.losses import FocalLoss, DiceFocalLoss
from models.networks import AttentionResUNet_Deeper_noLatent
from utils.eval_loop import eval_loop_triplet
from torch.utils.tensorboard import SummaryWriter


def msk_pth_fn_eval(img_pth):
    return img_pth.replace('/img/','/msk/').replace('flair/','')
def opt_pth_fn(img_pth):
    return img_pth.replace('/img/','/opt/').replace('flair/','')

def img_pth_fn1(img_pth):
    return img_pth.replace('flair/','t1sub/')
def img_pth_fn2(img_pth):
    return img_pth.replace('flair/','t2/')

img_pth_fns = [img_pth_fn1, img_pth_fn2]
    
if __name__ == '__main__':
    opt_pth_fn = None
    random.seed()
    execution_ID = generate_random_sequence(length=8)
    
    parser = argparse.ArgumentParser(description="Example script using argparse")
    parser.add_argument("dataset_key", type=str, help="dataset_key")
    parser.add_argument("num_slices", type=int, help="num_slices_sampled")
    parser.add_argument("tr_key", type=str, help="num_slices_sampled")
    parser.add_argument("pat_selector", type=str, help="pat_selector_key")
    parser.add_argument("slice_selector", type=str, help="slice_selector_key")
    parser.add_argument("--cuda_id", type=int, default=2, help="num_slices_sampled")
    parser.add_argument("--num_classes", type=int, default=2, help="num_slices_sampled")
    parser.add_argument("--img_size", type=int, default=512, help="num_slices_sampled")
    
    args = parser.parse_args()
    print(args)
    random.seed(42)
    
    num_epochs = 1400
    num_slices_sampled = args.num_slices
    pat_selector= args.pat_selector
    slice_selector=args.slice_selector
    
    num_classes = args.num_classes
    
    img_size = args.img_size
    interval = 7
    dataset_key = args.dataset_key
    tr_key = args.tr_key
    tunning_run = False
    device = f'cuda:{args.cuda_id}'
    model = AttentionResUNet_Deeper_noLatent(in_channels=3, out_channels=num_classes).to(device)
    optimizer  = AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(device='cuda')
    loss_fn = DiceFocalLoss(include_background=False, to_onehot_y=True, softmax=True, batch=True) 
    loss_fn_name = str(loss_fn.__class__).split('.')[-1][:-2]
    
    def msk_pth_fn_tr(img_pth):
        img_pth_tokens = (img_pth.replace('/img/',f'/{tr_key}/').replace('flair/','')).split('/')
        return f'{"/".join(img_pth_tokens[:-1])}/appx_{img_pth_tokens[-1]}'
    
    all_ids = sorted([pth.split('/')[-1].replace('pat','') for pth in glob(f'../datasets/{dataset_key}/slices_2d/img/{pat_selector}')])
    for i in range(3):
        random.shuffle(all_ids)
    
    test_size = int(len(all_ids)*.2)
    trainval_ids = all_ids[test_size:] 
    test_ids = all_ids[:test_size]
    
    for i in range(3):
        random.shuffle(trainval_ids)
    
    val_size = int(len(trainval_ids)*.2)
    
    if tunning_run:
        train_ids = trainval_ids[val_size:]
        val_ids = trainval_ids[:val_size]
    else:
        train_ids = trainval_ids
        val_ids = test_ids
    
    
    trans_size = A.Compose([
        A.Normalize(0.,1.),
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_REPLICATE),         
    ], additional_targets={'mask1':'mask'})
    
    trans_train= A.Compose([
        A.HorizontalFlip(p=.5),
        A.VerticalFlip(p=0.5),
        A.Affine(scale=(.9,1.1),translate_percent=(-.1,.1), rotate=(-30,30), border_mode=cv2.BORDER_REPLICATE, p=0.5),
        ToTensorV2()], additional_targets={'mask1':'mask'}
    )
    
    trans_eval = A.Compose(
        [ToTensorV2()], additional_targets={'mask1':'mask'}
    )
    
    train_img_pths = []
    eval_img_pths  = []
    train_img_weight=[]
    train_max_size = {idx: len(glob(f'../datasets/{dataset_key}/slices_2d/img/pat{idx}/flair/{slice_selector}.npy')) for idx in train_ids}
    train_selected_size={idx:0 for idx in train_ids}
    
    while num_slices_sampled>0:
        for i in np.random.choice(train_ids, len(train_ids), replace=False):
            if train_max_size[i] > 0:
                train_max_size[i]-=1
                train_selected_size[i]+=1
                num_slices_sampled -= 1
                if num_slices_sampled ==0:
                    break
            else:
                train_ids.remove(i)
                
    for idx, cnt in train_selected_size.items():
        if cnt == 0:
            continue
        train_img_pths.extend(random.sample(glob(f'../datasets/{dataset_key}/slices_2d/img/pat{idx}/flair/{slice_selector}.npy'),k=cnt))
        train_img_weight.extend([1/cnt] * cnt)
    for idx in val_ids:
        eval_img_pths.extend(glob(f'../datasets/{dataset_key}/slices_2d/img/pat{idx}/flair/{slice_selector}.npy'))
    sampler = WeightedRandomSampler(train_img_weight, num_samples=len(train_img_pths), replacement=True)

    subdir_ex_fn = lambda x: x.split('/')[-2]
    
    train_batchsize= 18
    eval_batchsize = 64
        
    train_dataset = FullySupervisedDataset2D_MultiChannel(train_img_pths, img_pth_fns, msk_pth_fn_tr, None, \
                                                          subdir_ex_fn, trans_size, trans_train, [(4,3)])
    
    eval_dataset = FullySupervisedDataset2D_MultiChannel(eval_img_pths, img_pth_fns, msk_pth_fn_eval, opt_pth_fn,\
                                                         subdir_ex_fn, trans_size, trans_eval, [(4,3)])
    
    eval_slice_cnt = eval_dataset.get_slice_count()
    
    train_loader = DataLoader(train_dataset, batch_size=train_batchsize, sampler=sampler, num_workers=1)
    eval_loader = DataLoader(eval_dataset, batch_size=eval_batchsize, num_workers=16, pin_memory=True, persistent_workers=True) 
    
    writer = SummaryWriter(log_dir=f'runs/{dataset_key}_{execution_ID}_{tr_key.replace("/","-")}_{len(train_img_pths)}slices')
    
    for epoch in range(num_epochs):
        model.train()
        losses = []
        for img, msk, opt in train_loader:
            
            optimizer.zero_grad()
            with torch.autocast(device_type='cuda'):
                img = img.to(device, non_blocking=True)
                msk = msk.to(device, non_blocking=True)[:,None].permute([0,2,3,1])
                out = model(img).permute([0,2,3,1])
                valid = torch.logical_and(opt.to(device, non_blocking=True)==0, msk[..., 0]!=255)
                
                loss = loss_fn(out[valid], msk[valid])
            if np.isnan(loss.item()):
                continue
    
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            losses.append(loss.item())
    
        writer.add_scalar('loss/train', np.mean(losses), epoch)
        
        if epoch % interval == interval-1:
    
            I_vol_sum, U_vol_sum = eval_loop_triplet(model,eval_loader, eval_slice_cnt, num_classes, device)
            IoUs = (I_vol_sum+1e-4)/(U_vol_sum+1e-4)
            mIOUs = IoUs.mean(dim=0)
            mDices = ((2*IoUs)/(1+IoUs)).mean(dim=0).detach().cpu().numpy()
    
            for _cls, val in enumerate(mDices):
                writer.add_scalar(f'Dice/{_cls}', val, epoch)
            writer.add_scalar(f'Dice/avg', mDices[1:].mean(), epoch)
