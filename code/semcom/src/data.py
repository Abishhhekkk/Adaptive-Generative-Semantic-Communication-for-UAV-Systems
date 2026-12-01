import numpy as np, yaml
from torch.utils.data import DataLoader, Subset
import torchvision, torchvision.transforms as T

def load_cfg(path="config.yaml"): return yaml.safe_load(open(path))

def get_loaders(cfg, num_workers=2):
    root, bs = cfg["data"]["root"], cfg["train"]["batch_size"]
    norm = T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    tr_t = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    ev_t = T.Compose([T.ToTensor(), norm])
    full_tr = torchvision.datasets.CIFAR10(root, True, tr_t, download=True)
    full_ev = torchvision.datasets.CIFAR10(root, True, ev_t, download=True)
    test = torchvision.datasets.CIFAR10(root, False, ev_t, download=True)
    perm = np.random.RandomState(cfg["data"]["split_seed"]).permutation(len(full_tr))
    nv = cfg["data"]["val_size"]
    tr_idx, va_idx = perm[nv:], perm[:nv]
    mk = lambda ds, shuf: DataLoader(ds, bs, shuffle=shuf, num_workers=num_workers)
    return mk(Subset(full_tr, tr_idx), True), mk(Subset(full_ev, va_idx), False), mk(test, False)
