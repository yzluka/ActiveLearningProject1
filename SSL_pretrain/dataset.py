import torch
import numpy as np
from torch.utils.data import Dataset

class ImageDataset(Dataset):
    def __init__(self, img_pths, transform=None):
        self.img_pths = img_pths
        self.transform = transform

    def __len__(self):
        return len(self.img_pths)

    def __getitem__(self, idx):
        img = np.load(self.img_pths[idx]).astype('float32')

        transformed = self.transform(image=img)

        return transformed['image']

class ImageDataset_multiChannel(Dataset):
    def __init__(self, img_pths, primary_key, other_key_list, transform=None):
        self.img_pths = img_pths
        self.transform = transform
        self.primary_key = primary_key
        self.other_key_list = other_key_list

    def __len__(self):
        return len(self.img_pths)

    def __getitem__(self, idx):
        img = [np.load(self.img_pths[idx]).astype('float32')]
        for other_key in self.other_key_list:
            img.append(np.load(self.img_pths[idx].replace(self.primary_key, other_key)).astype('float32'))
        img = np.stack(img,axis=-1)
        transformed = self.transform(image=img)

        return transformed['image']
        
class ImageMaskDataset(Dataset):
    def __init__(self, img_pths, transform=None):
        self.img_pths = img_pths
        self.transform = transform

    def __len__(self):
        return len(self.img_pths)

    def __getitem__(self, idx):
        img = np.load(self.img_pths[idx]).astype('float32')
        msk = np.load(self.img_pths[idx].replace('/img/','/msk/'))


        transformed = self.transform(image=img, mask = msk)

        return transformed['image']