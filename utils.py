import sys
import os
import torch
import torch.nn as nn
import numpy as np
import tqdm
from show_tsne import get_embed

class Logger(object):
    def __init__(self, fpath=None, mode='w'):
        self.console = sys.stdout
        self.file = None
        if fpath is not None:
            self.file = open(fpath, mode)

    def __del__(self):
        self.close()

    def __enter__(self):
        pass

    def __exit__(self, *args):
        self.close()

    def write(self, msg):
        self.console.write(msg)
        if self.file is not None:
            self.file.write(msg)

    def flush(self):
        self.console.flush()
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())

    def close(self):
        self.console.close()
        if self.file is not None:
            self.file.close()


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def set_seed(seed):
    """Sets seed"""
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_y_p(g, n_places):
    y = g // n_places
    p = g % n_places
    return y, p


def update_dict(acc_groups, y, g, logits):
    preds = torch.argmax(logits, axis=1)
    correct_batch = (preds == y)
    g = g.cpu()
    for g_val in np.unique(g):
        mask = g == g_val
        n = mask.sum().item()
        corr = correct_batch[mask].sum().item()
        acc_groups[g_val].update(corr / n, n)


def write_dict_to_tb(writer, dict, prefix, step):
    for key, value in dict.items():
        writer.add_scalar(f"{prefix}{key}", value, step)


def get_results(acc_groups, get_yp_func=None):
    groups = acc_groups.keys()
    results = {
            f"acc_{g}": round(acc_groups[g].avg, 4)
            for g in groups
    }

    all_correct = sum([acc_groups[g].sum for g in groups])
    all_total = sum([acc_groups[g].count for g in groups])
    results.update({"m_acc" : round(all_correct / all_total, 4)})
    results.update({"w_acc" : min(results.values())})
    return results


def evaluate(model, loader, multitask=False, predict_place=False, get_yp_func=None, dname=None):
    model.eval()
    # pred = []
    acc_groups = {g_idx : AverageMeter() for g_idx in range(loader.dataset.n_groups)}

    with torch.no_grad():
        for x, y, g, p in loader:
            x, y, p = x.cuda(), y.cuda(), p.cuda()
            if predict_place:
                y = p
            logits = model(x)
            logits = logits[0] if isinstance(logits, tuple) else logits
            # pred.append(logits.argmax(-1, keepdim=True))

            update_dict(acc_groups, y, g, logits)
    model.train()
    # pred = torch.cat(pred, dim=0).squeeze()
    return get_results(acc_groups)
    # return get_results(acc_groups, get_yp_func), pred


def evaluate_hist(model, loader, d_hist=128, predict_place=False, get_yp_func=None, dname=None):
    model.eval()
    # pred = []
    acc_groups = {g_idx : AverageMeter() for g_idx in range(loader.dataset.n_groups)}

    with torch.no_grad():
        for x, y, g, p in loader:
            x, y, p = x.cuda(), y.cuda(), p.cuda()
            if predict_place:
                y = p
            x_fea, _, _ = get_embed(model, x)
            fea_list = [torch.histogram(row.cpu(), bins=d_hist, range=(0.,5.), density=True)[0].view(1,-1) for row in x_fea.detach()]
            fea = torch.cat(fea_list)
            logits = model.fc_hist(fea.cuda())

            update_dict(acc_groups, y, g, logits)
    model.train()
    # pred = torch.cat(pred, dim=0).squeeze()
    return get_results(acc_groups)
    # return get_results(acc_groups, get_yp_func), pred


class MultiTaskHead(nn.Module):
    def __init__(self, n_features, n_classes_list):
        super(MultiTaskHead, self).__init__()
        self.fc_list = [
            nn.Linear(n_features, n_classes).cuda()
            for n_classes in n_classes_list
        ]

    def forward(self, x):
        outputs = []
        for head in self.fc_list:
            out = head(x)
            outputs.append(out)
        return outputs