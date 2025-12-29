import torch, os
import numpy as np
from glob import glob
import torchio as tio
from torch.utils.data import Dataset
from collections import Counter
from skimage.morphology import label 
class PthDataset2DTr(Dataset):
    def __init__(self, main_pths, selected_regions, trans):
        super().__init__()

        self.main_pths = main_pths
        self.selected_regions = selected_regions
        
        self.trans = trans
        
    def __len__(self):
        return len(self.main_pths)

    def __getitem__(self):
        raise  NotImplementedError('')


class Dataset_2D_img_msk_obs(PthDataset2DTr):
    def __init__(self, img_pths, selected_regions, trans, msk_pth_fn, obs_pth_fn):
        
        super().__init__(img_pths, selected_regions, trans)
        self.img_pths = self.main_pths
        self.msk_pth_fn = msk_pth_fn
        self.obs_pth_fn = obs_pth_fn

    def get_pth_dict(self, idx):
        img_pth = self.img_pths[idx]    
        return {'img_pth': img_pth, 'msk_pth':self.msk_pth_fn(img_pth), 'obs_pth':self.obs_pth_fn(img_pth)}
        
    def __getitem__(self, idx):
        selecteed_patch_ids = self.selected_regions[idx]
        
        pth_dict = self.get_pth_dict(idx)
        img_pth, msk_pth, obs_pth = map(pth_dict.get, ['img_pth','msk_pth','obs_pth'])
        _img, _msk, _obs = map(np.load, [img_pth, msk_pth, obs_pth])
        img, msk, obs = self.pre_processing(_img, _msk, _obs)
        obs = np.isin(obs, selecteed_patch_ids+obs.min()).astype(np.float32).squeeze()
        transformed = self.trans(image = img, mask = msk, mask1 = obs)
        return self.post_processing(transformed)
    
    def pre_processing(self, _img, _msk, _obs):
        img, msk = map(lambda x: x.astype(np.float32).squeeze(), [_img, _msk])
        return img, msk, _obs.astype('int')
        

    def post_processing(self, transformed):
        img, msk, obs = map(transformed.get, ['image','mask','mask1'])
        return img, msk.long(), obs.float()

class Dataset_2D_img_msk_obs_resizable(Dataset):
    def __init__(self, img_pths, selected_regions, size_trans, trans,spx_dir):
        
        super().__init__()
        self.img_pths = img_pths
        self.selected_regions = selected_regions
        self.size_trans = size_trans
        self.trans = trans
        self.spx_dir = spx_dir
        assert len(self.img_pths) == len(self.selected_regions)

    def __len__(self):
        return len(self.img_pths)
        
    def __getitem__(self, idx):
        img_pth = self.img_pths[idx]
        pat_key, slice_key = img_pth.split('/')[-2:]
        
        msk_pth = f'{self.spx_dir}/{pat_key}/appx_{slice_key}'
        obs_pth = f'{self.spx_dir}/{pat_key}/spx_{slice_key}'
        selected_region = self.selected_regions[idx]
        img = self.size_trans(image = np.load(img_pth).astype(np.float32).squeeze())['image']
        # selected_region = np.concatenate((np.array([0]),selected_region),axis=0)
        msk = np.load(msk_pth).astype(np.float32).squeeze()
        obs = np.isin(np.load(obs_pth), selected_region).astype(np.float32).squeeze()
        transformed = self.trans(image = img, mask = msk, mask1 = obs)
        return transformed['image'], transformed['mask'].long(), transformed['mask1'].long() 
