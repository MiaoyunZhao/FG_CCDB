"""
Copyright (C) 2019 NVIDIA Corporation.  All rights reserved.
Licensed under the CC BY-NC-SA 4.0 license
(https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
"""
import os.path
from PIL import Image

import torch.utils.data as data
import torch
import torchvision
# from style_aug import style_augmentation
import numpy as np
import pickle
import scipy.io as sio

def add_imgs(imgs, outdir, nrow=8):
    imgs = imgs / 2 + 0.5
    imgs = torchvision.utils.make_grid(imgs, nrow=nrow, pad_value=1)
    torchvision.utils.save_image(imgs, outdir, nrow=nrow, pad_value=1)


def default_loader(path):
    return Image.open(path).convert('RGB')


def default_filelist_reader(filelist):
    im_list = []
    with open(filelist, 'r') as rf:
        for line in rf.readlines():
            im_path = line.strip()
            im_list.append(im_path)
    return im_list


IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
    '.tif', '.TIF', '.tiff', '.TIFF',
]


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir, test_data='', max_dataset_size=float("inf")):
    images = []
    assert os.path.isdir(dir), '%s is not a valid directory' % dir

    for root, _, fnames in sorted(os.walk(dir)):
        if len(fnames)>0:
            if not root.replace('\\', '/').split('/')[6]==test_data:
                for fname in fnames:
                    if is_image_file(fname):
                        # path = os.path.join(root, fname)
                        # path = os.path.join(root.split('/')[-1], fname)

                        path = root.replace('\\', '/')
                        path = path.split('/')[-2] +'/'+ path.split('/')[-1] +'/'+ fname
                        images.append(path)
    return images[:min(max_dataset_size, len(images))]


class ImageLabelFilelist(data.Dataset):
    def __init__(self,
                 img_file='',
                 loader=default_loader,
                 split=None,
                 transform=None,
                 balance=False,
                 half=None,
                 sub_idx=None,
                 py=None):

        self.img_file = img_file
        self.loader = loader

        data = sio.loadmat(self.img_file)
        self.split_array = torch.from_numpy(data['split'])
        self.x_array = torch.from_numpy(data['x'])
        self.y_array = np.squeeze(data['y'])
        self.group_array = np.squeeze(data['g'])
        if split == 'train':
            tmp_ind = self.split_array==0
        elif split == 'val':
            tmp_ind = self.split_array==1
        else:
            tmp_ind = self.split_array==2
        tmp_ind = tmp_ind.squeeze()
        self.group_array = self.group_array[tmp_ind]
        self.y_array = self.y_array[tmp_ind]
        self.x_array = self.x_array[tmp_ind]

        self.transform = transform
        self.n_classes = self.y_array.max()+1
        self.n_groups = self.group_array.max()+1
        self.c_idx = [np.where(self.y_array == c)[0] for c in range(self.n_classes)]

        if balance:
            for g in self.c_idx:
                np.random.shuffle(g)

            NNmin = np.bincount(self.y_array).min()
            inds = []
            for ib in range(self.n_classes):
                inds.append(self.c_idx[ib][:NNmin])

            inds = np.concatenate(inds)
            self.group_array = self.group_array[inds]
            self.y_array = self.y_array[inds]
            self.x_array = self.x_array[inds]

        if half is not None:
            if isinstance(half, float):
                ind = np.random.rand(len(self.y_array),) < half
                self.group_array = self.group_array[ind]
                self.y_array = self.y_array[ind]
                self.x_array = self.x_array[ind]
            else:
                ind = []
                for iii, g in enumerate(self.c_idx):
                    tmp = int((self.y_array==iii).sum() * half[iii])
                    np.random.shuffle(g)
                    ind.append(g[:tmp])
                ind = np.concatenate(ind)
                self.group_array = self.group_array[ind]
                self.y_array = self.y_array[ind]
                self.x_array = self.x_array[ind]


        if sub_idx is not None:
            ind = sub_idx
            self.group_array = self.group_array[ind]
            if py is None:
                self.y_array = self.y_array[ind]
            else:
                self.y_array = py

            self.x_array = self.x_array[ind]

        self.classes = self.y_array.max()+1
        self._y_counts = torch.tensor(np.bincount(self.y_array))

        print('Data loader')
        print("\tNumber of classes: %d" % (self.classes))
        print('Number of each group', np.bincount(self.group_array))
        print('Number of each class', np.bincount(self.y_array))


    def __getitem__(self, index):

        img = self.x_array[index]
        y = self.y_array[index]
        g = self.group_array[index]

        # if self.transform is not None:
        #     img = self.transform(img)
        #     # img_aug = self.transform(img_aug)

        return img, y, g, index

    def __len__(self):
        return len(self.y_array)

'''
sio.savemat('CivilComments_classbalance.mat', {'x_array': self.x_array.data.cpu().numpy(),
                                       'group_array': self.group_array,
                                       'y_array': self.y_array,
                                       'inds': inds})
'''