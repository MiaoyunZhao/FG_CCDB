import copy

import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter

import numpy as np
import os
import tqdm
import argparse
import sys
from collections import defaultdict
import json
import torch.nn.functional as F
from functools import partial

from my_attention import CustomBertSelfAttention, build_sliding_attention_mask
from wb_data import WaterBirdsDataset, get_loader, get_transform_cub, log_data
from wb_data_Cbalance import WaterBirdsDataset as WaterBirdsDataset_bl
from utils import MultiTaskHead
from utils import Logger, AverageMeter, set_seed, evaluate, get_y_p
from utils import update_dict, get_results, write_dict_to_tb
from show_tsne import feat, MNIST_CNN_fc, plot_tsne, BertWrapper, get_optim
from pytorch_transformers import BertForSequenceClassification
from torchvision import transforms
from torch import nn

''' stage1: use class label
    stage2: use bias prediction as label'''


def ctr_loss(z, y, num_class=None, device=None, ratio=None):
    N = z.shape[0]
    mat = torch.eye(num_class).to(device)
    y_onehot = mat[y]
    A2 = (z ** 2).sum(dim=1).reshape((-1, 1))
    B2 = (z ** 2).sum(dim=1)
    D = A2 + B2 - 2 * z.mm(z.t())
    # print('============',y_onehot.sum(0,keepdim=True))
    # y_balance = y_onehot/(y_onehot.sum(0,keepdim=True)+1e-5)
    y_balance = y_onehot
    mask = y_balance.mm(y_balance.t()).to(device)
    mask = mask/mask.sum()

    loss = (D*mask).sum()
    return loss


class MLP_ula_v0(nn.Module):
    # n_outputs = 256
    n_outputs = 100
    def __init__(
            self, in_dim, h_dim: int=100, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.ReLU(inplace=True),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(inplace=True),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(inplace=True),
            )
        self.fc = nn.Linear(h_dim, num_classes)
    def forward(self, x):
        fea = self.net(x.flatten(1))
        out = self.fc(fea)
        return out


def which_data(dname, basedir=None, test_dir=None, half=None, sub_idx=None,update_g=False,cbalance=False):
    if dname == 'cCIFAR10':
        from dataset_cifar import ImageLabelFilelist as imageread
        target_resolution = (128, 128)
        train_transform = get_transform_cub(target_resolution=target_resolution, train=True, augment_data=args.augment_data, scale=1.)
        test_transform = get_transform_cub(target_resolution=target_resolution, train=False, augment_data=None, scale=1.)

        trainset = imageread(basedir, stage='train', transform=test_transform, half=half, sub_idx=sub_idx,update_g=update_g)
        testset_dict = {
            # 'wb': imageread(test_dir, stage='test', transform=test_transform),
            'wb_val': imageread(basedir, stage='val', transform=test_transform),
        }
    elif dname == 'cMNIST':
        from dataset_cmnist import ImageLabelFilelist as imageread
        input_size = 28
        test_transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5],std=[0.5, 0.5, 0.5])
        ])

        trainset = imageread(basedir, stage='train', transform=test_transform, half=half, sub_idx=sub_idx,update_g=update_g)
        testset_dict = {
            'wb': imageread(test_dir, stage='test', transform=test_transform),
            'wb_val': imageread(basedir, stage='val', transform=test_transform),
        }
    elif dname =='CivilComments':
        from dataset_civil_org import ImageLabelFilelist as imageread
        trainset = imageread(img_file=args.data_dir,split='train', half=half, sub_idx=sub_idx)
        testset_dict = {
            # 'wb': imageread(img_file=args.data_dir,split="test"),
            'wb_val': imageread(img_file=args.data_dir,split="val", half=0.1),
        }
    
    else:
        # target_resolution = (128,128)
        target_resolution = (224,224)
        train_transform = get_transform_cub(target_resolution=target_resolution, train=False, augment_data=args.augment_data, scale=1.)
        test_transform = get_transform_cub(target_resolution=target_resolution, train=False, augment_data=args.augment_data, scale=1.)
        if cbalance:
            trainset = WaterBirdsDataset_bl(basedir=basedir, split="train", transform=test_transform, half=half,
                                         sub_idx=sub_idx)
        else:
            trainset = WaterBirdsDataset(basedir=basedir, split="train", transform=test_transform, half=half, sub_idx=sub_idx)
        testset_dict = {
            'wb': WaterBirdsDataset(basedir=test_dir, split="test", transform=test_transform),
            'wb_val': WaterBirdsDataset(basedir=test_dir, split="val", transform=test_transform),
        }
    return trainset, testset_dict


parser = argparse.ArgumentParser(description="Train model on waterbirds data")
parser.add_argument(
    "--data_dir", type=str,
    default=None,
    help="Train dataset directory")
parser.add_argument(
    "--test_wb_dir", type=str,
    default=None,
    help="Test data directory, regular waterbirds")
parser.add_argument(
    "--test_grey_dir", type=str,
    default=None,
    help="Test data directory, waterbirds w/o background")
parser.add_argument(
    "--test_places_dir", type=str,
    default=None,
    help="Test data directory, places")
parser.add_argument(
    "--output_dir", type=str,
    default="logs/",
    help="Output directory")

parser.add_argument("--pretrained_model", action='store_true', help="Use pretrained model")
parser.add_argument("--reweight_classes", action='store_true', help="Reweight classes")
parser.add_argument("--reweight_places", action='store_true', help="Reweight based on place")
parser.add_argument("--reweight_groups", action='store_true', help="Reweight groups")
parser.add_argument("--augment_data", action='store_true', help="Train data augmentation")
parser.add_argument("--scheduler", action='store_true', help="Learning rate scheduler")
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--num_epochs", type=int, default=300)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--momentum_decay", type=float, default=0.9)
parser.add_argument("--init_lr", type=float, default=0.001)
parser.add_argument("--eval_freq", type=int, default=1)
parser.add_argument("--seed", type=int, default=1)

# Target
parser.add_argument("--multitask", action='store_true', help="Predict label and group")
parser.add_argument("--predict_place", action='store_true', help="Predict label and group")

#Understanding exps
# parser.add_argument("--no_minority_groups", action='store_true',
#                     help="Remove all minority group examples from the train data")
parser.add_argument("--num_minority_groups_remove", type=int, required=False, default=0)

parser.add_argument("--resume", type=str, default=None)


args = parser.parse_args()


# dname = 'cMNIST'
# dname = 'cCIFAR10'
# dname = 'WB'
# dname = 'CA'
dname = 'CivilComments'
# device = torch.

if dname == 'WB':
    args.output_dir = '/home/user/workspace/deep_feature_reweighting-main/wb_results/'
    args.pretrained_model = True
    args.num_epochs = 20
    args.weight_decay = 1e-3
    args.batch_size = 32
    args.init_lr = 1e-3
    args.eval_freq = 1
    args.data_dir = '/home/user/workspace/data/distri_shift/cub/data/waterbird_complete95_forest2water2/'
    args.test_wb_dir = '/home/user/workspace/data/distri_shift/cub/data/waterbird_complete95_forest2water2/'
    args.augment_data = True
    args.seed = 0
    half = 0.1
    # c_num = torch.tensor([3498+184,1057+56])
    # half = c_num.max()/c_num *0.1
    reweight_classes = True
    num_class = 2
    lamd_ctr = 0.01
    use_ctr = True
elif dname == 'CA':
    args.output_dir = '/home/user/workspace/deep_feature_reweighting-main/results_celeba/'
    args.pretrained_model = True
    args.num_epochs = 10
    args.weight_decay = 1e-4
    args.batch_size = 128
    args.init_lr = 1e-3
    args.eval_freq = 1
    args.data_dir = '/home/user/workspace/data/distri_shift/CelebA/data/'
    args.test_wb_dir = '/home/user/workspace/data/distri_shift/CelebA/data/'
    args.augment_data = True
    args.seed = 0
    num_class = 2
    # c_num = torch.tensor([71629+66874,22880+1387])
    # half = c_num.max()/c_num *0.1
    # half = 0.1
    half = [0.1, 0.57]
    reweight_classes = False
    # lamd_ctr = 1e-4
    use_ctr = False
elif dname == 'CivilComments':
    # args.output_dir = '/home/user/workspace/deep_feature_reweighting-main/results_civil_2/'
    args.output_dir = '/home/user/workspace/deep_feature_reweighting-main/results_civil_usectr/'
    args.pretrained_model = True
    args.num_epochs = 10
    args.weight_decay = 1e-4
    args.batch_size = 64
    args.init_lr = 1e-5
    args.eval_freq = 1
    args.data_dir = '/home/user/workspace/data/distri_shift/CivilComments/CivilComments_org.mat'
    # args.data_dir = '/home/user/workspace/data/distri_shift/CivilComments/CivilComments_classbalance.mat'
    args.test_wb_dir = args.data_dir
    args.augment_data = True
    args.scheduler =True
    args.seed = 0
    num_class = 2
    # rr = (11940 + 18575)/(143627 + 94895)
    # half = [rr*0.1, 1.0*0.1]

    rr = (143627 + 94895)/(11940 + 18575)
    half = [0.1, rr*0.1]

    # half = 0.1
    num_hidden_layers = 8
    reweight_classes = False
    lamd_ctr = 0.01
    use_ctr = True

elif dname == 'cCIFAR10':
    pct = 5
    args.output_dir = '/home/user/workspace/deep_feature_reweighting-main/results_cifar%spct/'%pct
    args.pretrained_model = True
    args.num_epochs = 20
    args.weight_decay = 1e-3
    args.batch_size = 128*2
    args.init_lr = 1e-3
    args.eval_freq = 1
    root ='/home/user/workspace/data/distri_shift/cifar10c/cifar10c/'
    args.data_dir = root + '%spct/'%pct
    args.test_wb_dir = root + 'test/'
    args.augment_data = True
    args.seed = 0
    half = 0.5
    reweight_classes = True
    num_class = 10
    lamd_ctr = 0.01
    use_ctr = True
elif dname == 'cMNIST':
    pct = 0.5 # 5
    args.output_dir = '/home/user/workspace/deep_feature_reweighting-main/results_mnist%spct/'%pct
    args.pretrained_model = True
    args.num_epochs = 20
    args.weight_decay = 1e-3
    args.batch_size = 128
    args.init_lr = 1e-3
    args.eval_freq = 1
    root = '/home/user/workspace/data/distri_shift/cmnist/cmnist/'
    args.data_dir = root + '%spct/'%pct
    args.test_wb_dir = root + 'test/'
    args.augment_data = True
    args.seed = 0
    half = 0.5
    reweight_classes = True
    num_class = 10
    lamd_ctr = 0.01
    use_ctr = True


assert args.reweight_groups + args.reweight_classes <= 1
assert args.multitask + args.predict_place <= 1

print('Preparing directory %s' % args.output_dir)
os.makedirs(args.output_dir, exist_ok=True)
with open(os.path.join(args.output_dir, 'command.sh'), 'w') as f:
    f.write(' '.join(sys.argv))
    f.write('\n')

with open(os.path.join(args.output_dir, 'args.json'), 'w') as f:
    args_json = json.dumps(vars(args))
    f.write(args_json)

set_seed(args.seed)


writer = SummaryWriter(log_dir=args.output_dir)
logger = Logger(os.path.join(args.output_dir, 'log.txt'))

splits = ["train", "test", "val"]


''' data load '''
trainset, testset_dict = which_data(dname, basedir=args.data_dir, test_dir=args.test_wb_dir,half=half,cbalance=False)


loader_kwargs = {'batch_size': args.batch_size, 'num_workers': 4, 'pin_memory': True}
train_loader = get_loader(
    trainset, train=True, reweight_groups=args.reweight_groups,
    reweight_classes=reweight_classes, reweight_places=args.reweight_places, **loader_kwargs)
test_loader_dict = {}
loader_kwargs = {'batch_size': args.batch_size*2, 'num_workers': 4, 'pin_memory': True}
for test_name, testset_v in testset_dict.items():
    test_loader_dict[test_name] = get_loader(
        testset_v, train=False, reweight_groups=None,
        reweight_classes=None, reweight_places=None, **loader_kwargs)

# get_yp_func = partial(get_y_p, n_places=trainset.n_places)
# log_data(logger, trainset, testset_dict['wb'], get_yp_func=get_yp_func)

'''  Model  '''
n_classes = trainset.n_classes
if dname == 'cCIFAR10':
    model = torchvision.models.resnet18(pretrained=args.pretrained_model)
    d = model.fc.in_features
    model.fc = torch.nn.Linear(d, n_classes)
elif dname == 'cMNIST':
    # model = MLP_ula(3*28*28)
    # from show_tsne import get_embed_FC as get_embed
    # from show_tsne import feat_FC as feat
    model = MNIST_CNN_fc([3,28,28])
elif dname in ['CivilComments']:
    ckp = '/home/user/workspace/IB-IRM-main/CS-CMNIST/domainbed/scripts/ bert-base-uncased'

    model = BertWrapper(
        BertForSequenceClassification.from_pretrained(
            ckp, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, num_hidden_layers=num_hidden_layers,
            num_labels=trainset.n_classes))
    # model.net.dropout = nn.Dropout(0.0, inplace=False)
    # model.net.bert.pooler.activation = nn.ReLU()

    # for i in range(len(model.net.bert.encoder.layer)):
    #     model.net.config.is_decoder = False
    #     model.net.bert.encoder.layer[i].attention.self = CustomBertSelfAttention(model.net.config)
    #
    # custom_mask = build_sliding_attention_mask(300, window_size=2)
    # attention_mask = (1.0 - custom_mask) * -1e9

else:
    model = torchvision.models.resnet50(pretrained=args.pretrained_model)
    d = model.fc.in_features
    model.fc = torch.nn.Linear(d, n_classes)

model.cuda()
if dname in ['MultiNLI', 'CivilComments']:
    optimizer, scheduler = get_optim(model, args)
else:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

    if args.scheduler:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.num_epochs)
    else:
        scheduler = None

criterion = torch.nn.CrossEntropyLoss()
logger.flush()

''' **************
0 train original
******************'''
if 1:
    for epoch in range(args.num_epochs):
        model.train()
        loss_meter = AverageMeter()
        acc_groups = {g_idx : AverageMeter() for g_idx in range(trainset.n_groups)}

        for batch in tqdm.tqdm(train_loader):
            x, y, g, p = batch # p is idx
            x, y, g, p = x.cuda(), y.cuda(), g.cuda(), p.cuda()

            optimizer.zero_grad()
            if dname == 'cMNIST':
                x_fea, logits, _ = model.get_embed(x)
            elif dname in ['CivilComments']:
                _, logits, x_fea = model(x, labels=y)
            else:
                logits = model(x, labels=y)
            # logits = model(x)
            loss = criterion(logits, y)
            if use_ctr:
                loss_ctr = ctr_loss(x_fea, y, num_class=num_class, device=x.device)
                loss = loss + lamd_ctr*loss_ctr
            loss.backward()
            optimizer.step()

            loss_meter.update(loss, x.size(0))
            update_dict(acc_groups, y, g, logits)

        if args.scheduler:
            scheduler.step()
        logger.write(f"Epoch {epoch}\t Loss: {loss_meter.avg}\n")
        results = get_results(acc_groups)
        logger.write(f"Train results \n")
        logger.write(str(results) + "\n")
        tag = "places_" if args.predict_place else ""
        write_dict_to_tb(writer, results, "train/" + tag, epoch)

        if epoch % args.eval_freq == 0:
            # Iterating over datasets we test on
            for test_name, test_loader in test_loader_dict.items():
                results = evaluate(model, test_loader, args.multitask, args.predict_place)
                tag = test_name
                if test_name == "wb":
                    tag = "wb_birds"
                write_dict_to_tb(writer, results, "test_{}/".format(tag), epoch)
                logger.write("Test results \n")
                logger.write(str(results))

            torch.save(
                model.state_dict(), os.path.join(args.output_dir, 'half_tmp_checkpoint.pt'))

        logger.write('\n')

    torch.save(model.state_dict(), os.path.join(args.output_dir, 'half_final_checkpoint.pt'))
''' **************
0 still class label 
******************'''
if 1:
    # if dname == 'CivilComments':
    #     half = [half[0]*5, half[1]]
    ''' (02)select subdata '''
    if 1:
        trainset, _ = which_data(dname, basedir=args.data_dir, test_dir=args.test_wb_dir,cbalance=False)
        loader_kwargs = {'batch_size': 512, 'num_workers': 4, 'pin_memory': True}

        train_loader = get_loader(
            trainset, train=True, reweight_groups=args.reweight_groups,set_shuffle=True,
            reweight_classes=False, reweight_places=args.reweight_places, **loader_kwargs)

        dict = torch.load(os.path.join(args.output_dir, 'half_final_checkpoint.pt'))
        model.load_state_dict(dict)
        model.eval()
        if dname in ['cMNIST']:
            all_x, all_y, all_g, all_idx, all_py, all_fea = model.feat(train_loader)
        else:
            all_x, all_y, all_g, all_idx, all_py, all_fea = feat(model, train_loader, dname=dname)
        sub_idx = []
        for i in range(n_classes):
            tmp = all_x[all_y==i,i] *1.
            tmp_idx = copy.deepcopy(all_idx[all_y==i])
            sort_s = np.argsort(tmp)
            if isinstance(half, float):
                tmp_idx_out = tmp_idx[sort_s[-int(len(tmp) * half):]]
            else:
                tmp_idx_out = tmp_idx[sort_s[-int(len(tmp) * half[i]):]]
            sub_idx.append(tmp_idx_out)

        sub_idx = np.concatenate(sub_idx)

        print('the number groups == :', [(all_g[sub_idx]==iii).sum() for iii in range(trainset.n_groups)])
        sy = all_y[sub_idx]
        sp = all_g[sub_idx]
        print('outlier number =:',(sy!=sp).sum())
        rrind = np.random.rand(len(all_y),) < 0.1
        plot_tsne(all_fea[rrind], all_y[rrind], all_g[rrind], name='civil_train_sub')
        # plot_tsne(all_fea[sub_idx], all_y[sub_idx], all_g[sub_idx], name='civil_train_sub')
        # w_class = torch.tensor([(sy==i).sum() for i in range(num_class)]).cuda()
        # w_class = w_class.max()/w_class
        # print('w_class = ', w_class)
        # criterion = torch.nn.CrossEntropyLoss(weight=w_class)

    ''' (03)train bias '''
    if 1:
        trainset, _ = which_data(dname, basedir=args.data_dir, test_dir=args.test_wb_dir, sub_idx=sub_idx,cbalance=False)
        loader_kwargs = {'batch_size': args.batch_size, 'num_workers': 4, 'pin_memory': True}
        train_loader = get_loader(
            trainset, train=True, reweight_groups=args.reweight_groups,set_shuffle=False,
            reweight_classes=reweight_classes, reweight_places=args.reweight_places, **loader_kwargs)

        # model.cuda()
        '''  Model  '''
        if 1:
            n_classes = trainset.n_classes
            if dname == 'cCIFAR10':
                model = torchvision.models.resnet18(pretrained=args.pretrained_model)
                d = model.fc.in_features
                model.fc = torch.nn.Linear(d, n_classes)
            elif dname == 'cMNIST':
                # model = MLP_ula(3 * 28 * 28)
                # from show_tsne import get_embed_FC as get_embed
                # from show_tsne import feat_FC as feat
                model = MNIST_CNN_fc([3,28,28])
            elif dname in ['CivilComments']:
                ckp = '/home/user/workspace/IB-IRM-main/CS-CMNIST/domainbed/scripts/ bert-base-uncased'
                model = BertWrapper(
                    BertForSequenceClassification.from_pretrained(
                        ckp, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, num_hidden_layers=num_hidden_layers,
                        num_labels=trainset.n_classes))
                # model.net.bert.pooler.activation = nn.ReLU()
            else:
                model = torchvision.models.resnet50(pretrained=args.pretrained_model)
                d = model.fc.in_features
                model.fc = torch.nn.Linear(d, n_classes)

            model.cuda()
            if dname in ['CivilComments']:
                optimizer, scheduler = get_optim(model, args)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

        for epoch in range(args.num_epochs):
            model.train()
            loss_meter = AverageMeter()
            acc_groups = {g_idx: AverageMeter() for g_idx in range(trainset.n_groups)}
            if args.multitask:
                acc_place_groups = {g_idx: AverageMeter() for g_idx in range(trainset.n_groups)}

            # for batch in tqdm.tqdm(train_loader):
            for batch in train_loader:
                x, y, g, p = batch
                x, y, g, p = x.cuda(), y.cuda(), g.cuda(), p.cuda()

                optimizer.zero_grad()
                # logits = model(x)
                if dname == 'cMNIST':
                    x_fea, logits, _ = model.get_embed(x)
                if dname in ['CivilComments']:
                    _, logits, x_fea = model(x, labels=y)
                else:
                    x_fea, logits, _ = get_embed(model, x)

                loss = criterion(logits, y)
                if use_ctr:
                    loss_ctr = ctr_loss(x_fea, y, num_class=num_class, device=x.device)
                    loss = loss + lamd_ctr*loss_ctr
                loss.backward()
                optimizer.step()

                loss_meter.update(loss, x.size(0))
                update_dict(acc_groups, y, g, logits)

            if args.scheduler:
                scheduler.step()
            logger.write(f"Epoch {epoch}\t Loss: {loss_meter.avg}\n")
            results = get_results(acc_groups)
            logger.write(f"Train results \n")
            logger.write(str(results) + "\n")
            tag = "places_" if args.predict_place else ""
            write_dict_to_tb(writer, results, "train/" + tag, epoch)

            images = x[:4]
            # np.save(os.path.join(args.output_dir, "data.npy"), images.detach().cpu().numpy())
            # TODO: fix data visualization in tensorboard
            images_concat = torchvision.utils.make_grid(
                images, nrow=2, padding=2, pad_value=1.)
            writer.add_image("data/", images_concat, epoch)

            if epoch % args.eval_freq == 0:
                # Iterating over datasets we test on
                for test_name, test_loader in test_loader_dict.items():
                    results = evaluate(model, test_loader, args.multitask, args.predict_place)
                    if args.multitask and test_name == "wb":
                        results, results_places = results
                        write_dict_to_tb(writer, results_places, "test_wb_places/", epoch)
                        logger.write("Test results \n")
                        logger.write(str(results))
                    elif args.multitask:
                        results, _ = results
                    tag = test_name
                    if test_name == "wb":
                        tag = "wb_birds" if not args.predict_place else "wb_places"
                    write_dict_to_tb(writer, results, "test_{}/".format(tag), epoch)
                    logger.write("Test results \n")
                    logger.write(str(results))

                torch.save(
                    model.state_dict(), os.path.join(args.output_dir, 'half_tmp_checkpoint.pt'))

            logger.write('\n')

        torch.save(model.state_dict(), os.path.join(args.output_dir, 'bias_checkpoint-0.pt'))
''' **************
1 still class label 
******************'''
if 1:
    # half = half*2
    ''' (12)select subdata '''
    if 1:
        trainset, _ = which_data(dname, basedir=args.data_dir, test_dir=args.test_wb_dir,cbalance=False)
        loader_kwargs = {'batch_size': 512, 'num_workers': 4, 'pin_memory': True}
        train_loader = get_loader(
            trainset, train=True, reweight_groups=args.reweight_groups,set_shuffle=True,
            reweight_classes=False, reweight_places=args.reweight_places, **loader_kwargs)

        dict = torch.load(os.path.join(args.output_dir, 'bias_checkpoint-0.pt'))
        model.load_state_dict(dict)
        model.eval()
        if dname in ['cMNIST']:
            all_x, all_y, all_g, all_idx, all_py, all_fea = model.feat(train_loader)
        else:
            all_x, all_y, all_g, all_idx, all_py, all_fea = feat(model, train_loader, dname=dname)
        sub_idx = []
        # if dname =='cCIFAR10':
        #     half=0.05
        for i in range(n_classes):
            tmp = all_x[all_y==i,i] *1.
            tmp_idx = copy.deepcopy(all_idx[all_y==i])
            sort_s = np.argsort(tmp)
            if isinstance(half, float):
                tmp_idx_out = tmp_idx[sort_s[-int(len(tmp) * half):]]
            else:
                tmp_idx_out = tmp_idx[sort_s[-int(len(tmp) * half[i]):]]
            sub_idx.append(tmp_idx_out)

        sub_idx = np.concatenate(sub_idx)

        print('the number groups == :', [(all_g[sub_idx] == iii).sum() for iii in range(trainset.n_groups)])
        sy = all_y[sub_idx]
        sp = all_g[sub_idx]
        print('outlier number =:',(sy!=sp).sum())
        # plot_tsne(all_fea, all_y, all_g, name='cifar_train')
        # plot_tsne(all_fea[sub_idx], all_y[sub_idx], all_g[sub_idx], name='cifar_train_sub')
    ''' (13)train bias '''
    if 1:
        trainset, _ = which_data(dname, basedir=args.data_dir, test_dir=args.test_wb_dir, sub_idx=sub_idx,cbalance=False)
        loader_kwargs = {'batch_size': args.batch_size, 'num_workers': 4, 'pin_memory': True}
        train_loader = get_loader(
            trainset, train=True, reweight_groups=args.reweight_groups,set_shuffle=False,
            reweight_classes=reweight_classes, reweight_places=args.reweight_places,**loader_kwargs)

        # model.cuda()
        '''  Model  '''
        if 1:
            n_classes = trainset.n_classes
            if dname == 'cCIFAR10':
                model = torchvision.models.resnet18(pretrained=args.pretrained_model)
                d = model.fc.in_features
                model.fc = torch.nn.Linear(d, n_classes)
            elif dname == 'cMNIST':
                # model = MLP_ula(3 * 28 * 28)
                # from show_tsne import get_embed_FC as get_embed
                # from show_tsne import feat_FC as feat
                model = MNIST_CNN_fc([3,28,28])
            elif dname in ['CivilComments']:
                ckp = '/home/user/workspace/IB-IRM-main/CS-CMNIST/domainbed/scripts/ bert-base-uncased'
                model = BertWrapper(
                    BertForSequenceClassification.from_pretrained(
                        ckp, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, num_hidden_layers=num_hidden_layers,
                        num_labels=trainset.n_classes))
                # model.net.bert.pooler.activation = nn.ReLU()
            else:
                model = torchvision.models.resnet50(pretrained=args.pretrained_model)
                d = model.fc.in_features
                model.fc = torch.nn.Linear(d, n_classes)

            if dname in ['CivilComments']:
                optimizer, scheduler = get_optim(model, args)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
            model.cuda()
        best_val=0.
        for epoch in range(args.num_epochs):
            model.train()
            loss_meter = AverageMeter()
            acc_groups = {g_idx: AverageMeter() for g_idx in range(trainset.n_groups)}
            if args.multitask:
                acc_place_groups = {g_idx: AverageMeter() for g_idx in range(trainset.n_groups)}

            # for batch in tqdm.tqdm(train_loader):
            for batch in train_loader:
                x, y, g, idx = batch
                x, y = x.cuda(), y.cuda()

                if len(y)>=args.batch_size:
                    optimizer.zero_grad()
                    # y = torch.tensor(all_py[idx]).cuda()
                    # logits = model(x)
                    if dname == 'cMNIST':
                        x_fea, logits, _ = model.get_embed(x)
                    if dname in ['CivilComments']:
                        _, logits, x_fea = model(x, labels=y)
                    else:
                        x_fea, logits, _ = get_embed(model, x)

                    loss = criterion(logits, y)
                    if use_ctr:
                        loss_ctr = ctr_loss(x_fea, y, num_class=num_class, device=x.device)
                        loss = loss + lamd_ctr*loss_ctr
                    loss.backward()
                    optimizer.step()

                    loss_meter.update(loss, x.size(0))
                    update_dict(acc_groups, y, g, logits)

            if args.scheduler:
                scheduler.step()
            logger.write(f"Epoch {epoch}\t Loss: {loss_meter.avg}\n")
            results = get_results(acc_groups)
            logger.write(f"Train results \n")
            logger.write(str(results) + "\n")
            tag = "places_" if args.predict_place else ""
            write_dict_to_tb(writer, results, "train/" + tag, epoch)

            images = x[:4]
            # np.save(os.path.join(args.output_dir, "data.npy"), images.detach().cpu().numpy())
            # TODO: fix data visualization in tensorboard
            images_concat = torchvision.utils.make_grid(
                images, nrow=2, padding=2, pad_value=1.)
            writer.add_image("data/", images_concat, epoch)

            if epoch % args.eval_freq == 0:
                # Iterating over datasets we test on
                for test_name, test_loader in test_loader_dict.items():
                    results = evaluate(model, test_loader, args.multitask, args.predict_place)
                    if args.multitask and test_name == "wb":
                        results, results_places = results
                        write_dict_to_tb(writer, results_places, "test_wb_places/", epoch)
                        logger.write("Test results \n")
                        logger.write(str(results))
                    elif args.multitask:
                        results, _ = results
                    tag = test_name
                    if test_name == "wb":
                        tag = "wb_birds" if not args.predict_place else "wb_places"
                        # if results["worst_accuracy"] > best_val:
                        #     best_val = results["worst_accuracy"]
                        #     torch.save(
                        #         model.state_dict(), os.path.join(args.output_dir, 'bias_checkpoint.pt'))
                        #     write_dict_to_tb(writer, results, "test_{}/".format(tag), epoch)
                        #     logger.write("Test results \n")
                        #     logger.write(str(results))

                    write_dict_to_tb(writer, results, "test_{}/".format(tag), epoch)
                    logger.write("Test results \n")
                    logger.write(str(results))

                # torch.save(
                #     model.state_dict(), os.path.join(args.output_dir, 'half_tmp_checkpoint.pt'))

            logger.write('\n')

        torch.save(model.state_dict(), os.path.join(args.output_dir, 'bias_checkpoint-1.pt'))
''' **************
2 still class label 
******************'''
if 1:
    ''' (2)select subdata '''
    if 1:
        trainset, _ = which_data(dname, basedir=args.data_dir, test_dir=args.test_wb_dir,cbalance=False)
        loader_kwargs = {'batch_size': 512, 'num_workers': 4, 'pin_memory': True}
        train_loader = get_loader(
            trainset, train=True, reweight_groups=args.reweight_groups,set_shuffle=True,
            reweight_classes=False, reweight_places=args.reweight_places, **loader_kwargs)

        dict = torch.load(os.path.join(args.output_dir, 'bias_checkpoint-1.pt'))
        model.load_state_dict(dict)
        model.eval()
        if dname in ['cMNIST']:
            all_x, all_y, all_g, all_idx, all_py, all_fea = model.feat(train_loader)
        else:
            all_x, all_y, all_g, all_idx, all_py, all_fea = feat(model, train_loader, dname=dname)
        sub_idx = []
        # if dname =='cCIFAR10':
        #     half=0.05
        for i in range(n_classes):
            tmp = all_x[all_y==i,i] *1.
            tmp_idx = copy.deepcopy(all_idx[all_y==i])
            sort_s = np.argsort(tmp)
            if isinstance(half, float):
                tmp_idx_out = tmp_idx[sort_s[-int(len(tmp) * half):]]
            else:
                tmp_idx_out = tmp_idx[sort_s[-int(len(tmp)*half[i]):]]
            sub_idx.append(tmp_idx_out)

        sub_idx = np.concatenate(sub_idx)

        print('the number groups == :', [(all_g[sub_idx] == iii).sum() for iii in range(trainset.n_groups)])
        sy = all_y[sub_idx]
        sp = all_g[sub_idx]
        print('outlier number =:',(sy!=sp).sum())
        # plot_tsne(all_fea, all_y, all_g, name='cifar_train')
        # plot_tsne(all_fea[sub_idx], all_y[sub_idx], all_g[sub_idx], name='cifar_train_sub')
    ''' (3)train bias '''
    if 1:
        trainset, _ = which_data(dname, basedir=args.data_dir, test_dir=args.test_wb_dir, sub_idx=sub_idx,cbalance=False)
        loader_kwargs = {'batch_size': args.batch_size, 'num_workers': 4, 'pin_memory': True}
        train_loader = get_loader(
            trainset, train=True, reweight_groups=args.reweight_groups,set_shuffle=False,
            reweight_classes=reweight_classes, reweight_places=args.reweight_places,**loader_kwargs)

        # model.cuda()
        '''  Model  '''
        if 1 :
            n_classes = trainset.n_classes
            if dname == 'cCIFAR10':
                model = torchvision.models.resnet18(pretrained=args.pretrained_model)
                d = model.fc.in_features
                model.fc = torch.nn.Linear(d, n_classes)
            elif dname == 'cMNIST':
                # model = MLP_ula(3 * 28 * 28)
                # from show_tsne import get_embed_FC as get_embed
                # from show_tsne import feat_FC as feat
                model = MNIST_CNN_fc([3,28,28])
            elif dname in ['CivilComments']:
                ckp = '/home/user/workspace/IB-IRM-main/CS-CMNIST/domainbed/scripts/ bert-base-uncased'
                model = BertWrapper(
                    BertForSequenceClassification.from_pretrained(
                        ckp, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, num_hidden_layers=num_hidden_layers,
                        num_labels=trainset.n_classes))
                model.net.bert.pooler.activation = nn.ReLU()
            else:
                model = torchvision.models.resnet50(pretrained=args.pretrained_model)
                d = model.fc.in_features
                model.fc = torch.nn.Linear(d, n_classes)

            model.cuda()

            if dname in ['CivilComments']:
                optimizer, scheduler = get_optim(model, args)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

        best_val=0.
        for epoch in range(args.num_epochs):
            model.train()
            loss_meter = AverageMeter()
            acc_groups = {g_idx: AverageMeter() for g_idx in range(trainset.n_groups)}
            if args.multitask:
                acc_place_groups = {g_idx: AverageMeter() for g_idx in range(trainset.n_groups)}

            # for batch in tqdm.tqdm(train_loader):
            for batch in train_loader:
                x, y, g, idx = batch
                x, y = x.cuda(), y.cuda()

                if len(y)>=args.batch_size:
                    optimizer.zero_grad()
                    # y = torch.tensor(all_py[idx]).cuda()
                    # logits = model(x)
                    if dname == 'cMNIST':
                        x_fea, logits, _ = model.get_embed(x)
                    if dname in ['CivilComments']:
                        _, logits, x_fea = model(x, labels=y)
                    else:
                        x_fea, logits, _ = get_embed(model, x)

                    loss = criterion(logits, y)
                    if use_ctr:
                        loss_ctr = ctr_loss(x_fea, y, num_class=num_class, device=x.device)
                        loss = loss + lamd_ctr*loss_ctr
                    loss.backward()
                    optimizer.step()

                    loss_meter.update(loss, x.size(0))
                    update_dict(acc_groups, y, g, logits)

            if args.scheduler:
                scheduler.step()
            logger.write(f"Epoch {epoch}\t Loss: {loss_meter.avg}\n")
            results = get_results(acc_groups)
            logger.write(f"Train results \n")
            logger.write(str(results) + "\n")
            tag = "places_" if args.predict_place else ""
            write_dict_to_tb(writer, results, "train/" + tag, epoch)

            images = x[:4]
            # np.save(os.path.join(args.output_dir, "data.npy"), images.detach().cpu().numpy())
            # TODO: fix data visualization in tensorboard
            images_concat = torchvision.utils.make_grid(
                images, nrow=2, padding=2, pad_value=1.)
            writer.add_image("data/", images_concat, epoch)

            if epoch % args.eval_freq == 0:
                # Iterating over datasets we test on
                for test_name, test_loader in test_loader_dict.items():
                    results = evaluate(model, test_loader, args.multitask, args.predict_place)
                    if args.multitask and test_name == "wb":
                        results, results_places = results
                        write_dict_to_tb(writer, results_places, "test_wb_places/", epoch)
                        logger.write("Test results \n")
                        logger.write(str(results))
                    elif args.multitask:
                        results, _ = results
                    tag = test_name
                    if test_name == "wb":
                        tag = "wb_birds" if not args.predict_place else "wb_places"
                        # if results["worst_accuracy"] > best_val:
                        #     best_val = results["worst_accuracy"]
                        #     torch.save(
                        #         model.state_dict(), os.path.join(args.output_dir, 'bias_checkpoint.pt'))
                        #     write_dict_to_tb(writer, results, "test_{}/".format(tag), epoch)
                        #     logger.write("Test results \n")
                        #     logger.write(str(results))

                    write_dict_to_tb(writer, results, "test_{}/".format(tag), epoch)
                    logger.write("Test results \n")
                    logger.write(str(results))

                # torch.save(
                #     model.state_dict(), os.path.join(args.output_dir, 'half_tmp_checkpoint.pt'))

            logger.write('\n')

        torch.save(model.state_dict(), os.path.join(args.output_dir, 'bias_checkpoint-2.pt'))


''' test '''
trainset, _ = which_data(dname, basedir=args.data_dir, test_dir=args.test_wb_dir,update_g=True,cbalance=False)
train_loader = get_loader(
    trainset, train=True, reweight_groups=args.reweight_groups,set_shuffle=True,
    reweight_classes=args.reweight_classes, reweight_places=args.reweight_places, **loader_kwargs)

dict = torch.load(os.path.join(args.output_dir, 'bias_checkpoint-0.pt'))
# dict = torch.load(os.path.join(args.output_dir, 'half_final_checkpoint.pt'))
model.load_state_dict(dict)

if dname =='cMNIST':
    model.eval()
    all_x, all_y, all_g, all_idx, all_py, all_fea = model.feat(train_loader)
    model.train()
else:
    all_x, all_y, all_g, all_idx, all_py, all_fea = feat(model, train_loader, dname=dname)


# plot_tsne(all_fea, all_y, all_py, name='cifar_train')
if dname in ['cMNIST', 'cCIFAR10']:
    diff = 1 - (all_py == all_y) * 1
    pred_g = all_py * 2 + diff
else:
    pred_g = all_y * 2 + all_py

if dname == 'CA':
    gt_g = 2 * (all_g//2) + 1 - all_g%2
else:
    gt_g = all_g
print('outlier number =:',(pred_g==gt_g).mean())
group_paccs = [(pred_g==gt_g)[gt_g == g].mean()
                             for g in range(num_class*2)]
print('pred group accuracy wrt gt =:',group_paccs)
group_paccs = [(pred_g==gt_g)[pred_g == g].mean()
                             for g in range(num_class*2)]
print('pred group accuracy wrt pr=:',group_paccs)
print('end')


