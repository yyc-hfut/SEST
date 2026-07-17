import numpy as np
import random
import torch
import os
import shutil
from torch.utils.data import Dataset
import torch.nn as nn

def set_random_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def compute_min_max(dataloader):
    global_min = None
    global_max = None

    for batch in dataloader:
        data = batch[0]  

        
        batch_min_1 = torch.min(data, dim=0)[0]
        batch_max_1 = torch.max(data, dim=0)[0]

        
        batch_min = torch.min(batch_min_1, dim=0)[0]
        batch_max = torch.max(batch_max_1, dim=0)[0]

        if global_min is None:
            global_min = batch_min
            global_max = batch_max
        else:
            global_min = torch.min(global_min, batch_min)
            global_max = torch.max(global_max, batch_max)

    return global_min.numpy(), global_max.numpy()


def compute_mean_std(dataloader):
    n_samples = 0
    mean = None
    
    for batch in dataloader:
        data = batch[0]  
        batch_size = data.size(0)
        
        batch_mean_1 = torch.mean(data, dim=0)
        batch_mean = torch.mean(batch_mean_1, dim=0)
        if mean is None:
            mean = batch_mean * batch_size
        else:
            mean += batch_mean * batch_size
        n_samples += batch_size
    mean /= n_samples
    
    var = None
    for batch in dataloader:
        data = batch[0]
        
        batch_var_1 = torch.mean((data - mean) ** 2, dim=0)
        batch_var = torch.mean(batch_var_1, dim=0)
        if var is None:
            var = batch_var * batch_size
        else:
            var += batch_var * batch_size
    var /= n_samples
    std = torch.sqrt(var + 1e-8)  
    return mean.cpu().numpy(), std.cpu().numpy()

class StandardizedDataset(Dataset):
    def __init__(self, dataset, mean, std):
        self.dataset = dataset
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        data = sample[0]
        standardized_data = (data - self.mean) / (self.std + 1e-8)
        return (standardized_data, *sample[1:])


def initialize_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0, std=1 / np.sqrt(m.weight.size(1)))
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class NormalizedDataset(Dataset):
    def __init__(self, dataset, global_min, global_max):
        self.dataset = dataset
        self.global_min = global_min
        self.global_max = global_max

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        data = sample[0]
        normalized_data = (data - self.global_min) / (self.global_max - self.global_min + 1e-8)
        return (normalized_data, *sample[1:])
