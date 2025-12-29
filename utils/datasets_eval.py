import torch, os
import numpy as np
from glob import glob
import torchio as tio
from torch.utils.data import Dataset
from collections import Counter

class Dataset_2D_eval_uncategorized(Dataset):
    def __init__(self, img_pths, subdir_extraction_fn, trans, post_processing = lambda x:x):
        self.img_pths = img_pths
        self.trans = trans
        self.img_pths.sort()
        self.counter =  Counter(map(subdir_extraction_fn,self.img_pths))
        self.slice_count = [i[1] for i in sorted(self.counter.items(),key= lambda x: x[0])]
        self.post_processing = post_processing

    def get_img_and_msk(self, idx):
        img_pth = self.img_pths[idx]
        img = np.load(img_pth).astype(np.float32).squeeze()
        msk_pth = img_pth.replace('/img','/msk')
        msk = np.load(msk_pth) if os.path.exists(msk_pth) else np.zeros_like(img,dtype='uint8')
        return img, msk

    def __len__(self):
        return len(self.img_pths)
        
    def trans_img_and_msk(self, img, msk):
            return self.trans(image = img, mask = msk)
        
    def __getitem__(self, idx):
        img, msk = self.get_img_and_msk(idx)
        transformed = self.trans_img_and_msk(img, msk)

        img_out = self.post_processing(transformed['image'])
        msk_out = transformed['mask'].long()
        return img_out, msk_out
    
    def get_slice_count(self):
        return self.slice_count
        
    def get_slice_counter(self):
        return self.counter

class Dataset_2D_eval_uncategorized_triplet(Dataset):
    def __init__(self, img_pths, trans, post_processing = lambda x:x):
        self.img_pths = img_pths
        self.trans = trans
        self.img_pths.sort()
        
    def get_img_msk_opt_obs(self, idx):
        img_pth = self.img_pths[idx]
        msk_pth = img_pth.replace('/img','/msk')
        opt_pth = img_pth.replace('/img','/opt')
        
        img = np.load(img_pth).squeeze()
        msk = np.load(msk_pth) if os.path.exists(msk_pth) else np.zeros_like(img,dtype='uint8')
        opt = np.load(opt_pth) if os.path.exists(opt_pth) else np.zeros_like(img,dtype='uint8')
        
        return img, msk, opt

    def __len__(self):
        return len(self.img_pths)
        
        
    def __getitem__(self, idx):
        img, msk, opt = self.get_img_msk_opt_obs(idx)
        transformed = self.trans(image = img, mask = msk, mask1 = opt)

        return transformed['image'].float(), transformed['mask'].long(), transformed['mask1'].long()
    