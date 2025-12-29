import os, torch
import numpy as np
from glob import glob
from torch.utils.data import Dataset
import torch.nn.functional as F

class scoreMapDataset(Dataset):
    def __init__(self, scoremap_pths):
        self.scoremap_pths = scoremap_pths
    def __len__(self):
        return len(self.scoremap_pths)
    
    def __getitem__(self, idx):
        pth = self.scoremap_pths[idx]
        data = torch.from_numpy(np.load(pth))

        return data, pth, data.shape
    

def scoreMap_collate_fn(batch):
    shapes = torch.stack([torch.tensor(item[2]) for item in batch])
    a = torch.amax(shapes, dim=0, keepdim=True)
    pad_width = a-shapes

    tensors = torch.stack([F.pad(item[0], (0,r,0,d), mode='constant', value=0) for item, (d, r) in zip(batch, pad_width)])
    
    
    strings = [item[1] for item in batch]              # Collect strings
    return tensors.unsqueeze(1), strings, shapes



class SliceDataset2D_FullSliceUncategorized(Dataset):
    def __init__(self, img_pths, trans):
        self.img_pths = img_pths
        self.trans = trans
        
    def __len__(self):
        return len(self.img_pths)
    
    def __getitem__(self, idx):
        img_pth = self.img_pths[idx]
        msk_pth = img_pth.replace('/img','/msk')
    
        _img = np.load(img_pth).squeeze()
        _msk = np.load(msk_pth).squeeze() if os.path.exists(msk_pth) else np.zeros_like(_img, dtype='uint8')
        
        transformed = self.trans(image = _img, mask = _msk)
        
        return transformed['image'], transformed['mask']

class SliceDataset2D_PartialSliceUncategorized(Dataset):
    def __init__(self, img_root, msk_pths, trans):
        self.img_root = img_root
        self.msk_pths = msk_pths
        self.trans = trans
        self.getImgSubpth = lambda x: x.split('/')[-1].replace('-','/')

    def __len__(self):
        return len(self.msk_pths)
    
    def __getitem__(self, idx):
        msk_pth = self.msk_pths[idx]
        img_pth = f'{self.img_root}/{self.getImgSubpth(msk_pth)}'
        
        _img = np.load(img_pth).squeeze()
        _msk = np.load(msk_pth).squeeze()
        
        transformed = self.trans(image = _img, mask = _msk)
        
        return transformed['image'], transformed['mask']

            
        