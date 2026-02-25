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
    assert os.path.isdir(dir), '%s is not a valid directory' % dir

    for root, _, fnames in sorted(os.walk(dir)):
        if len(fnames)>0:
            if s_l=='train':
                if root.find('align')>=0 or root.find('conflict')>=0:
                    for fname in fnames:
                        if is_image_file(fname):
                            path = root.replace('\\', '/')
                            path = path.split('/')[-2] +'/'+ path.split('/')[-1] +'/'+ fname
                            images.append(path)
            elif s_l == 'val':
                if root.find('valid')>=0:
                    for fname in fnames:
                        if is_image_file(fname):
                            path = root.replace('\\', '/')
                            path = path.split('/')[-1] +'/'+ fname
                            images.append(path)
            elif s_l == 'test':
                    for fname in fnames:
                        if is_image_file(fname):
                            path = root.replace('\\', '/')
                            path = path.split('/')[-1] +'/'+ fname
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
                 update_g = False,
                 group_info=None):
        # self.pkl_file = pkl_file
        self.stage = stage
        self.img_file = img_file
        self.loader = loader
        self.im_list = make_dataset(self.img_file, s_l=self.stage)

        if self.stage == 'train':
            self.classes = sorted(list(set([path.split('/')[1] for path in self.im_list])))
            self.class_to_idx = {self.classes[i]: i for i in range(len(self.classes))}
            self.doms = sorted(list(set([path.split('_')[2].split('.')[0] for path in self.im_list])))
            self.dom_to_idx = {self.doms[i]: i for i in range(len(self.doms))}

            self.imgs = [(self.img_file + im_path.split(' ')[0], self.class_to_idx[im_path.split('/')[1]],
                          self.dom_to_idx[im_path.split('_')[2].split('.')[0]]
                          ) for im_path in self.im_list]
        elif self.stage == 'val':
            self.classes = sorted(list(set([path.split('_')[1] for path in self.im_list])))
            self.class_to_idx = {self.classes[i]: i for i in range(len(self.classes))}
            self.doms = sorted(list(set([path.split('_')[2].split('.')[0] for path in self.im_list])))
            self.dom_to_idx = {self.doms[i]: i for i in range(len(self.doms))}

            self.imgs = [(self.img_file + im_path.split(' ')[0], self.class_to_idx[im_path.split('_')[1]],
                          self.dom_to_idx[im_path.split('_')[2].split('.')[0]]
                          ) for im_path in self.im_list]
        elif self.stage == 'test':
            self.classes = sorted(list(set([path.split('/')[0] for path in self.im_list])))
            self.class_to_idx = {self.classes[i]: i for i in range(len(self.classes))}
            self.doms = sorted(list(set([path.split('_')[2].split('.')[0] for path in self.im_list])))
            self.dom_to_idx = {self.doms[i]: i for i in range(len(self.doms))}

            self.imgs = [(self.img_file + im_path.split(' ')[0], self.class_to_idx[im_path.split('/')[0]],
                          self.dom_to_idx[im_path.split('_')[2].split('.')[0]]
                          ) for im_path in self.im_list]

        self.transform = transform
        self.n_classes = len(self.classes)
        self.n_groups = self.n_classes
        if not half is None:
            self.imgs = [tmp for tmp in self.imgs if np.random.rand()<half]
        if sub_idx is not None:
            self.imgs = [self.imgs[tmp] for tmp in sub_idx]

        self.y_array = np.array([tmp[1] for tmp in self.imgs])
        self.y_counts = torch.tensor([(self.y_array==i).sum() for i in range(self.n_classes)])
        self.update_g = update_g
        print('Data loader')
        print("\tNumber of classes: %d" % (self.n_classes))
        self.group_info = group_info
        n_groups = np.max(self.group_info) + 1
        self.g_idx = [np.where(self.group_info == g)[0] for g in range(n_groups)]

    def __getitem__(self, index):

        img_all, y_all, p_all = [], [], []
        y_all = torch.zeros(self.g_idx.__len__(),1).long()
        p_all = torch.zeros(self.g_idx.__len__(), 1).long()
        for g in self.g_idx:
            np.random.shuffle(g)
        ''' equally one for each group '''
        # img_batch = [self.imgs[g[0]] for g in self.g_idx]
        # g_all = np.concatenate([self.group_info[g[:1]] for g in self.g_idx])
        ''' 1:2 for major and minor group '''
        img_batch=[]
        g_all = []
        idx = []
        # det = 5
        det = 1
        for iii, g in enumerate(self.g_idx):
            if iii%2 == 0:
                img_batch.append(self.imgs[g[0]])
                g_all.append(self.group_info[g[:1]])
                idx.append(g[:1])
            else:
                img_batch = img_batch + [self.imgs[iii0] for iii0 in g[:det]]
                g_all.append(self.group_info[g[:det]])
                idx.append(g[:det])

        g_all = np.concatenate(g_all)
        idx = np.concatenate(idx)
        y_all = torch.zeros(g_all.__len__(),1).long()
        p_all = torch.zeros(g_all.__len__(), 1).long()
        for iii, (im_path, y, p) in enumerate(img_batch):
            img = self.loader(im_path)
            if self.transform is not None:
                img = self.transform(img)
            img_all.append(img.unsqueeze(0))
            y_all[iii] = y
            p_all[iii] = p
        img_all = torch.cat(img_all, dim=0)
        return img_all, y_all, g_all, p_all, idx

    def __len__(self):
        return len(self.imgs)
