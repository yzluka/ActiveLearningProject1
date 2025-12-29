import torch, os
import numpy as np
from torch.utils.data import Dataset
from collections import Counter
    

class FullySupervisedDataset2D(Dataset):
    def __init__(self, img_pths, msk_pth_fn, obs_pth_fn, subdir_extraction_fn, size_transform, aug_transform):
        self.img_pths = img_pths
        self.msk_pth_fn = msk_pth_fn
        self.obs_pth_fn = obs_pth_fn
        self.size_transform = size_transform
        self.aug_transform = aug_transform
        self.counter =  Counter(map(subdir_extraction_fn,self.img_pths))
        self.slice_count = [i[1] for i in sorted(self.counter.items(),key= lambda x: x[0])]
        
    def __len__(self):
        return len(self.img_pths)

    def __getitem__(self, idx):
        img_pth = self.img_pths[idx]
        msk_pth = self.msk_pth_fn(img_pth)
        assert img_pth != msk_pth
        _img = np.load(img_pth)
        _msk = np.load(msk_pth)
        _obs = np.zeros_like(_img) if self.obs_pth_fn == None else np.load(self.obs_pth_fn(img_pth))
        
        if _img.shape == _msk.shape:
            size_transformed = self.size_transform(image = _img, mask = _msk, mask1 = _obs)
            img, msk, obs = size_transformed['image'], size_transformed['mask'], size_transformed['mask1']
        else:
            size_transformed = self.size_transform(image = _img, mask = _obs)
            img, obs = size_transformed['image'], size_transformed['mask']
            msk = _msk 
            
        transformed = self.aug_transform(image = img, mask = msk, mask1 = obs)
        
        return transformed['image'].float(), transformed['mask'].long(), transformed['mask1'].long()
    
    def get_slice_count(self):
        return self.slice_count
        
    def get_slice_counter(self):
        return self.counter

class FullySupervisedDataset2D_MultiChannel(Dataset):
    def __init__(self, img_pths, secondary_pth_fns, msk_pth_fn, obs_pth_fn, subdir_extraction_fn, size_transform, aug_transform, mapper=[]):
        self.img_pths = img_pths
        self.secondary_pth_fns = secondary_pth_fns
        self.msk_pth_fn = msk_pth_fn
        self.obs_pth_fn = obs_pth_fn
        self.size_transform = size_transform
        self.aug_transform = aug_transform
        self.counter =  Counter(map(subdir_extraction_fn,self.img_pths))
        self.slice_count = [i[1] for i in sorted(self.counter.items(),key= lambda x: x[0])]
        self.mapper = mapper
        
    def __len__(self):
        return len(self.img_pths)

    def __getitem__(self, idx):
        img_pth = self.img_pths[idx]
        msk_pth = self.msk_pth_fn(img_pth)
        assert img_pth != msk_pth
        
        _temp_img = [np.load(img_pth)]
        
        for secondary_pth_fn in self.secondary_pth_fns:
            _temp_img.append(np.load(secondary_pth_fn(img_pth)))
            
            
        _img = np.stack(_temp_img, axis=-1)
        _msk = np.load(msk_pth)
        _obs = np.zeros_like(_img) if self.obs_pth_fn == None else np.load(self.obs_pth_fn(img_pth))
        if _obs.ndim==3:
            _obs = _obs[...,0]

        
        if _img.shape[:2] == _msk.shape[:2]:
            size_transformed = self.size_transform(image = _img, mask = _msk, mask1 = _obs)
            img, msk, obs = size_transformed['image'], size_transformed['mask'], size_transformed['mask1']
        else:
            size_transformed = self.size_transform(image = _img, mask = _obs)
            img, obs = size_transformed['image'], size_transformed['mask']
            msk = _msk 
            
        transformed = self.aug_transform(image = img, mask = msk, mask1 = obs)
        
        img_out = transformed['image'].float() 
        msk_out = transformed['mask'].long()
        opt_out = transformed['mask1'].long()

        for source, target in self.mapper:
            msk_out[msk_out==source] = target
            
        return img_out, msk_out, opt_out
    
    def get_slice_count(self):
        return self.slice_count
        
    def get_slice_counter(self):
        return self.counter
