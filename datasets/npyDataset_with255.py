import torch, os
import numpy as np
from torch.utils.data import Dataset


class MskPthDataset2D(Dataset):
    def __init__(self, msk_pths, msk_key, trans,  pre_processing = lambda x, y: (x, y), post_processing = lambda x:x):
        super().__init__()
        self.msk_pths = msk_pths
        self.msk_key = msk_key
        self.trans = trans
        self.pre_processing = pre_processing
        self.post_processing = post_processing
        
    def get_img_and_msk(self, idx):
        msk_pth = self.msk_pths[idx]
        img_pth = ('_'.join(msk_pth.split('_')[:-1])).replace(f'/{self.msk_key}/',f'/img/')+'.npy'
        img = np.load(img_pth).astype(np.float32).squeeze()
        msk = np.load(msk_pth).astype(np.float32).squeeze()
        
        return img, msk
    
    def __len__(self):
        return len(self.msk_pths)

    def __getitem__(self, idx): 
        _img, _msk = self.get_img_and_msk(idx)
        img, msk = self.pre_processing(_img, _msk)
        
        transformed = self.trans(image = img, mask = msk)
        img_out = self.post_processing(transformed['image'])
        return img_out.float(), transformed['mask'].long()
