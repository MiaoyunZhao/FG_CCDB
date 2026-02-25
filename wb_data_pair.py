import os
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import WeightedRandomSampler


class WaterBirdsDataset(Dataset):
    def __init__(self, basedir, split="train", transform=None, half=None, sub_idx=None,py=None, pg=None, dname='',
                 majority_only=False):
        try:
            split_i = ["train", "val", "test"].index(split)
        except ValueError:
            raise(f"Unknown split {split}")
        metadata_df = pd.read_csv(os.path.join(basedir, "metadata.csv"))
        print(len(metadata_df))
        self.metadata_df = metadata_df[metadata_df["split"] == split_i]
        print(len(self.metadata_df))
        self.basedir = basedir
        self.transform = transform
        self.y_array = self.metadata_df['y'].values
        self.p_array = self.metadata_df['place'].values
        self.n_classes = np.unique(self.y_array).size
        self.confounder_array = self.metadata_df['place'].values
        self.n_places = np.unique(self.confounder_array).size
        self.group_array = (self.y_array * self.n_places + self.confounder_array).astype('int')
        self.n_groups = self.n_classes * self.n_places
        self.filename_array = self.metadata_df['img_filename'].values
        tmp_y = self.y_array + 0
        self.c_idx = [np.where(tmp_y == c)[0] for c in range(self.n_classes)]
        if pg is not None:
            self.group_array = pg
        if half is not None:
            if isinstance(half, float):
                ind = np.random.rand(len(self.y_array),) < half
                self.group_array = self.group_array[ind]
                self.y_array = self.y_array[ind]
                self.confounder_array = self.confounder_array[ind]
                self.filename_array = [self.filename_array[i] for i,t in enumerate(ind) if t]
            else:
                ind = []
                for iii, g in enumerate(self.c_idx):
                    tmp = int((self.y_array==iii).sum() * half[iii])
                    np.random.shuffle(g)
                    ind.append(g[:tmp])
                ind = np.concatenate(ind)
                self.group_array = self.group_array[ind]
                self.y_array = self.y_array[ind]
                self.confounder_array = self.confounder_array[ind]
                self.filename_array = [self.filename_array[t] for i, t in enumerate(ind)]

        if sub_idx is not None:
            ind = sub_idx
            self.group_array = self.group_array[ind]
            if py is None:
                self.y_array = self.y_array[ind]
            else:
                self.y_array = py
            self.confounder_array = self.confounder_array[ind]
            self.filename_array = self.filename_array[ind]

        ''' majority '''
        if majority_only:
            if dname=='WB':
                ind = np.where((self.group_array==0) + (self.group_array==3))[0]
            elif dname == 'CA':
                ind = np.where((self.group_array==1) + (self.group_array==2))[0]
            self.group_array = self.group_array[ind]
            self.y_array = self.y_array[ind]
            self.confounder_array = self.confounder_array[ind]
            self.filename_array = [self.filename_array[i] for i in ind]
        ''' majority + minority'''
        if 0:
            ind = np.where((self.group_array==0) + (self.group_array==1))[0]
            self.group_array = self.group_array[ind]
            self.y_array = self.y_array[ind]
            self.confounder_array = self.confounder_array[ind]
            self.filename_array = [self.filename_array[i] for i in ind]

        # if dname == 'CA':
        #     ''' reverse the class and bias  '''
        #     tmp = self.y_array
        #     self.y_array = self.confounder_array
        #     self.confounder_array = tmp
        #     self.group_array = self.y_array *2 + self.confounder_array

        ''' for random pair select '''
        self.check_id = {}
        for iii in range(self.n_places):
            idx = np.where(self.confounder_array != iii)[0]
            self.check_id.update({'%d'%iii:idx})
        print('the number groups == :', (self.group_array == 0).sum(), (self.group_array == 1).sum(),
              (self.group_array == 2).sum(), (self.group_array == 3).sum())
        self.group_counts = (
                torch.arange(self.n_groups).unsqueeze(1) == torch.from_numpy(self.group_array)).sum(1).float()
        self.y_counts = (
                torch.arange(self.n_classes).unsqueeze(1) == torch.from_numpy(self.y_array)).sum(1).float()
        self.p_counts = (
                torch.arange(self.n_places).unsqueeze(1) == torch.from_numpy(self.p_array)).sum(1).float()

    def __len__(self):
        return len(self.filename_array)

    def __getitem__(self, idx):
        y0 = self.y_array[idx]
        g0 = self.group_array[idx]
        p0 = self.confounder_array[idx]
        img_path0 = os.path.join(self.basedir, self.filename_array[idx])
        img0 = Image.open(img_path0).convert('RGB')

        # if 0:
        #     idx1 = np.where(self.y_array!=y0)[0]
        # else:
        #     idx1 = np.where(self.confounder_array!=p0)[0]
        # idx1 = np.random.choice(idx1)

        idx1 = np.random.choice(self.check_id['%d'%p0])
        y1 = self.y_array[idx1]
        g1 = self.group_array[idx1]
        p1 = self.confounder_array[idx1]
        img_path1 = os.path.join(self.basedir, self.filename_array[idx1])
        img1 = Image.open(img_path1).convert('RGB')

        if self.transform:
            img0 = self.transform(img0)
            img1 = self.transform(img1)
        return img0, y0, g0, img1, y1, g1, idx

    def __getitem__0(self, idx):
        y0 = self.y_array[idx]
        g0 = self.group_array[idx]
        p0 = self.confounder_array[idx]
        img_path0 = os.path.join(self.basedir, self.filename_array[idx])
        img0 = Image.open(img_path0).convert('RGB')

        # if 1:
        #     idx1 = np.where(self.y_array!=y0)[0]
        # else:
        #     idx1 = np.where(self.confounder_array!=p0)[0]

        if g0 == 1 or g0 == 2:
        #if g0 == 0 or g0 == 3:
            idx1 = np.where(self.confounder_array!=p0)[0]
        else:
            idx1 = np.where(self.confounder_array==p0)[0]

        idx1 = np.random.choice(idx1)
        y1 = self.y_array[idx1]
        g1 = self.group_array[idx1]
        p1 = self.confounder_array[idx1]
        img_path1 = os.path.join(self.basedir, self.filename_array[idx1])
        img1 = Image.open(img_path1).convert('RGB')

        if self.transform:
            img0 = self.transform(img0)
            img1 = self.transform(img1)
        return img0, y0, g0, img1, y1, g1, idx

def get_transform_cub(target_resolution, train, augment_data=False, scale=None):
    if scale is None:
        scale = 256.0 / 224.0

    if (not train) or (not augment_data):
        # Resizes the image to a slightly larger square then crops the center.
        transform = transforms.Compose([
            transforms.Resize((int(target_resolution[0]*scale), int(target_resolution[1]*scale))),
            transforms.CenterCrop(target_resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.RandomResizedCrop(
                target_resolution,
                scale=(0.7, 1.0),
                ratio=(0.75, 1.3333333333333333),
                interpolation=2),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    return transform


def get_loader(data, train, reweight_groups, reweight_classes, reweight_places, set_shuffle=False, **kwargs):
    if not train: # Validation or testing
        assert reweight_groups is None
        assert reweight_classes is None
        assert reweight_places is None
        shuffle = False
        sampler = None
    elif not (reweight_groups or reweight_classes or reweight_places): # Training but not reweighting
        shuffle = True
        sampler = None
    elif reweight_groups:
        # Training and reweighting groups
        # reweighting changes the loss function from the normal ERM (average loss over each training example)
        # to a reweighted ERM (weighted average where each (y,c) group has equal weight)
        group_weights = len(data) / data.group_counts
        weights = group_weights[data.group_array]

        # Replacement needs to be set to True, otherwise we'll run out of minority samples
        sampler = WeightedRandomSampler(weights, len(data), replacement=True)
        shuffle = False
    elif reweight_classes:  # Training and reweighting classes
        class_weights = len(data) / data.y_counts
        weights = class_weights[data.y_array]
        sampler = WeightedRandomSampler(weights, len(data), replacement=True)
        shuffle = False
    else: # Training and reweighting places
        place_weights = len(data) / data.p_counts
        weights = place_weights[data.p_array]
        sampler = WeightedRandomSampler(weights, len(data), replacement=True)
        shuffle = False

    if set_shuffle:
        shuffle=False
    loader = DataLoader(
        data,
        shuffle=shuffle,
        sampler=sampler,
        **kwargs)
    return loader


def log_data(logger, train_data, test_data, val_data=None, get_yp_func=None):
    logger.write(f'Training Data (total {len(train_data)})\n')
    # group_id = y_id * n_places + place_id
    # y_id = group_id // n_places
    # place_id = group_id % n_places
    for group_idx in range(train_data.n_groups):
        y_idx, p_idx = get_yp_func(group_idx)
        logger.write(f'    Group {group_idx} (y={y_idx}, p={p_idx}): n = {train_data.group_counts[group_idx]:.0f}\n')
    logger.write(f'Test Data (total {len(test_data)})\n')
    for group_idx in range(test_data.n_groups):
        y_idx, p_idx = get_yp_func(group_idx)
        logger.write(f'    Group {group_idx} (y={y_idx}, p={p_idx}): n = {test_data.group_counts[group_idx]:.0f}\n')
    if val_data is not None:
        logger.write(f'Validation Data (total {len(val_data)})\n')
        for group_idx in range(val_data.n_groups):
            y_idx, p_idx = get_yp_func(group_idx)
            logger.write(f'    Group {group_idx} (y={y_idx}, p={p_idx}): n = {val_data.group_counts[group_idx]:.0f}\n')
