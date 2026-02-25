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


def make_dataset(dir, s_l=None, max_dataset_size=float("inf")):
    images = []
    dir = '%s/%s'%(dir, s_l)
    assert os.path.isdir(dir), '%s is not a valid directory' % dir

    for root, _, fnames in sorted(os.walk(dir)):
        if len(fnames)>0:
            for fname in fnames:
                if is_image_file(fname):
                    path = root.replace('\\', '/').replace('//', '/')
                    path = path.split('/')[-2] +'/'+ path.split('/')[-1] +'/'+ fname
                    images.append(path)

    return images[:min(max_dataset_size, len(images))]


class ImageLabelFilelist(data.Dataset):
    def __init__(self,
                 img_file='',
                 pkl_file='',
                 stage='',
                 loader=default_loader,
                 transform=None,
                 half=None,
                 sub_idx=None,
                 update_g=False):
        # self.pkl_file = pkl_file
        self.stage = stage
        self.img_file = img_file
        self.loader = loader
        self.im_list = make_dataset(self.img_file, s_l=self.stage)

        ''' split train and val 5% '''
        # idx = np.random.rand(len(self.im_list),)
        # sio.savemat('split_train_val.mat', {'idx': idx})
        idx = sio.loadmat('split_train_val.mat')['idx']
        if self.stage == 'train':
            tmp = idx.squeeze()>=0.05
            self.im_list = [self.im_list[i] for i,t in enumerate(tmp) if t]
        elif self.stage == 'val':
            tmp = idx.squeeze() < 0.05
            self.im_list = [self.im_list[i] for i,t in enumerate(tmp) if t]

        self.classes = sorted(list(set([path.split('/')[0] for path in self.im_list])))
        self.class_to_idx = {self.classes[i]: i for i in range(len(self.classes))}
        self.doms = sorted(list(set([path.split('/')[1] for path in self.im_list])))
        self.doms = ['grass', 'dim', 'snow', 'autumn', 'rock', 'water']
        self.dom_to_idx = {self.doms[i]: i for i in range(len(self.doms))}
        self.imgs = [(self.img_file + '%s/%s'%(stage,im_path), self.class_to_idx[im_path.split('/')[0]],
                      self.dom_to_idx[im_path.split('/')[1]]
                      ) for im_path in self.im_list]

        self.transform = transform
        self.n_classes = len(self.classes)
        self.n_groups = self.n_classes
        self.y_array = np.array([self.class_to_idx[path.split('/')[0]] for path in self.im_list])
        self.c_idx = [np.where(self.y_array == c)[0] for c in range(self.n_classes)]
        if not half is None:
            if isinstance(half, float):
                self.imgs = [tmp for tmp in self.imgs if np.random.rand()<half]
            else:
                ind = []
                for iii, g in enumerate(self.c_idx):
                    tmp = int((self.y_array==iii).sum() * half[iii])
                    np.random.shuffle(g)
                    ind.append(g[:tmp])
                ind = np.concatenate(ind)
                self.imgs = [self.imgs[i] for i in ind]

        if sub_idx is not None:
            self.imgs = [self.imgs[tmp] for tmp in sub_idx]

        self.y_array = np.array([tmp[1] for tmp in self.imgs])
        self.y_counts = torch.tensor([(self.y_array==i).sum() for i in range(self.n_classes)])
        print('y_count : ', self.y_counts)
        self.update_g = update_g
        print('Data loader')
        print("\tNumber of classes: %d" % (self.n_classes))

    def __getitem__(self, index):

        im_path, y, p = self.imgs[index]

        ''' change g for DFR group balance'''
        if self.update_g:
            if y==p:
                g0 = 0
            else:
                g0 = 1
            '''#1devide group within each class'''
            # g = y*2 + g0
            '''#2devide group within each color'''
            g = p*2 + g0
        else:
            g=p

        img = self.loader(im_path)

        if self.transform is not None:
            img = self.transform(img)
            # img_aug = self.transform(img_aug)
        if self.update_g:
            # return img, y, g, p
            return img, y, g, index
        else:
            return img, y, g, index

    def __len__(self):
        return len(self.imgs)
