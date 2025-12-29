import torch, os
import numpy as np
from glob import glob
import torchio as tio
from torch.utils.data import Dataset
from collections import Counter

class ImagePthDataset2D(Dataset):
    def __init__(self, img_pths, subdir_extraction_fn, trans, post_processing = lambda x:x):
        self.img_pths = img_pths
        self.trans = trans
        self.img_pths.sort()
        self.counter =  Counter(map(subdir_extraction_fn,self.img_pths))
        self.slice_count = [i[1] for i in sorted(self.counter.items(),key= lambda x: x[0])]
        self.post_processing = post_processing
    
    def __len__(self):
        return len(self.img_pths)

    def __getitem__(self):
        raise  NotImplementedError('')

    def get_slice_count(self):
        return self.slice_count
        
    def get_slice_counter(self):
        return self.counter


class Dataset_2D_img_msk_pair(ImagePthDataset2D):
    def __init__(self, img_pths, subdir_extraction_fn, trans, post_processing = lambda x:x, mask_dir_name = 'msk', pre_trans=None):
        super().__init__(img_pths, subdir_extraction_fn, trans, post_processing)
        self.mask_dir_name = mask_dir_name
        self.pre_trans = pre_trans
        
    def get_img_and_msk(self, idx):
        img_pth = self.img_pths[idx]
        img = np.load(img_pth).astype(np.float32).squeeze()
        if self.pre_trans != None:
            img = self.pre_trans(image=img)['image']
        msk_pth = img_pth.replace('/img',f'/{self.mask_dir_name}')
        msk = np.load(msk_pth) if os.path.exists(msk_pth) else np.zeros_like(img,dtype='uint8')
        return img, msk
        
    def __getitem__(self, idx):
        img, msk = self.get_img_and_msk(idx)
        transformed = self.trans(image = img, mask = msk)
        img_out = self.post_processing(transformed['image'])
        return img_out.float(), transformed['mask'].long()
    



class Dataset_2D_img_msk_opt_triplet(ImagePthDataset2D):
    def __init__(self, img_pths, subdir_extraction_fn, trans, post_processing = lambda x:x, mask_dir_name='msk'):
        super().__init__(img_pths, subdir_extraction_fn, trans, post_processing)
        self.mask_dir_name = mask_dir_name

    def get_img_msk_opt(self, idx):
        img_pth = self.img_pths[idx]
        msk_pth = img_pth.replace('/img',f'/{self.mask_dir_name}')
        opt_pth = img_pth.replace('/img','/opt')
        
        img = np.load(img_pth).astype(np.float32).squeeze()
        msk = np.load(msk_pth).astype('uint8') if os.path.exists(msk_pth) else np.zeros_like(img,dtype='uint8')
        opt = np.load(opt_pth).astype('uint8') if os.path.exists(opt_pth) else np.zeros_like(img,dtype='uint8')
        
        return img, msk, opt

        
        
    def __getitem__(self, idx):
        img, msk, opt = self.get_img_msk_opt(idx)
        
        transformed = self.trans(image = img, mask = msk, mask1 = opt)
        img_out = self.post_processing(transformed['image'])
        
        return transformed['image'].float(), transformed['mask'].long(), transformed['mask1'].long()
        
