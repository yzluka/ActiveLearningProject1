import torch
import os
import numpy as np
from torch.utils.data import Dataset
import torchio as tio
from glob import glob
import torch.nn.functional as F

class Dataset2DSSLSPX(Dataset):
    '''
    These images received a GT, thus need to be addressed by merging the belief map and the gt_map 
    '''
    def __init__(self, img_pths, spx_dir, selected_spx_dict, size_transform, transform, return_spx=False):
        super().__init__()
        self.img_pths = img_pths
        self.spx_dir = spx_dir
        self.selected_spx_dict = selected_spx_dict
        self.size_transform = size_transform
        self.transform = transform
        
    def __len__(self):
        return len(self.img_pths)
        
    def get_pths(self,idx):
        return img_pth, msk_pth, spx_pth

    def __getitem__(self,idx):
        img_pth = self.img_pths[idx]
        pat_id, slice_id = img_pth.split('/')[-2:]
        msk_pth = f'{self.spx_dir}/{pat_id}/appx_{slice_id}'
        spx_pth = f'{self.spx_dir}/{pat_id}/spx_{slice_id}'
        pth_key = f'{pat_id}/{slice_id}'

        img_np = np.load(img_pth)
        img = self.size_transform(image=img_np)['image']  # [H, W]
        
        spx = np.load(spx_pth)
        msk = np.load(msk_pth)
        
        transformed = self.transform(image=img, mask = msk, mask1 = spx)
        tensor_img = transformed['image'].float()
        tensor_msk = transformed['mask']
        tensor_spx = transformed['mask1']
        
        
        # selected_spx = self.selected_spx_dict[pth_key]
        # tensor_obs = torch.tensor(np.isin(tensor_spx.numpy(), selected_spx))

        # return tensor_img, tensor_msk, tensor_spx, tensor_obs, pth_key
        return tensor_img, tensor_msk, tensor_spx, pth_key
        