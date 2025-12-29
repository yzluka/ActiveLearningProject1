import torch, os
import numpy as np
from glob import glob
import torchio as tio
from torch.utils.data import Dataset

class MaskedDataset_byObsPth(Dataset):
    def __init__(self, obs_pths, get_img_pth, get_msk_pth, trans_crop, trans):
        self.obs_pths = obs_pths
        self.get_img_pth = get_img_pth
        self.get_msk_pth = get_msk_pth
        self.trans_crop = trans_crop
        self.trans = trans

    def __len__(self):
        return len(self.obs_pths)
            
    def __getitem__(self, idx):
        obs_pth = self.obs_pths[idx]
        img_pth = self.get_img_pth(obs_pth)
        msk_pth = self.get_msk_pth(obs_pth)
        
        obs = np.load(obs_pth).astype('float')
        img = np.load(img_pth)
        msk = np.load(msk_pth) if os.path.exists(msk_pth) else np.zeros_like(img,dtype='uint8')
        
        cropped = self.trans_crop(image = img, mask = msk)
        img, msk = map(cropped.get, ['image','mask'])
        obs = self.trans_crop(image=obs)['image']
        
        transformed  = self.trans(image = img, mask = obs, mask0 = msk)
    
        return transformed['image'], transformed['mask0'].long(), transformed['mask'].float()

class MaskedDataset(MaskedDataset_byObsPth):
    def __init__(self, obs_pths, get_img_pth, get_msk_pth, trans_crop, trans):
        super().__init__(obs_pths, get_img_pth, get_msk_pth, trans_crop, trans)


class MaskedDataset_byImgPth(Dataset):
    def __init__(self, img_pths, get_obs_pth, get_msk_pth, trans_crop, trans):
        self.img_pths = img_pths
        self.get_obs_pth = get_obs_pth
        self.get_msk_pth = get_msk_pth
        self.trans_crop = trans_crop
        self.trans = trans

    def __len__(self):
        return len(self.img_pths)
            
    def __getitem__(self, idx):
        img_pth = self.img_pths[idx]
        obs_pth = self.get_obs_pth(img_pth)
        msk_pth = self.get_msk_pth(img_pth)
        
        img = np.load(img_pth)
        obs = np.load(obs_pth) if os.path.exists(obs_pth) else np.zeros_like(img, dtype = 'float')
        msk = np.load(msk_pth) if os.path.exists(msk_pth) else np.zeros_like(img, dtype = 'uint8')
        
        cropped = self.trans_crop(image = img, mask = msk)
        img, msk = map(cropped.get, ['image','mask'])
        obs = self.trans_crop(image=obs)['image']
        
        transformed  = self.trans(image = img, mask = obs, mask0 = msk)
    
        return transformed['image'], transformed['mask0'].long(), transformed['mask'].float()

