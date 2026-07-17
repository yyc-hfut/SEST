import numpy as np
import os
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from ssi_stream_utils import Stream
from src.noxi_feature_processing import clip_feature_blocks


class CustomDataset(Dataset):
    def __init__(self, data_dir, modalities, phase, modalties_dim, sparse = False, sparse_num = 1, argument = False, perturb_ratio = 0.05, norm_data = False, clip_norm=False, clip_ranges=None, session_names=None):

        self.data_dir = data_dir
        self.modalities = modalities
        self.modalties_dim = [int(dim) for dim in modalties_dim]
        self.novice_data = []
        self.expert_data = []
        self.novice_labels = []
        self.expert_labels = []
        self.feature_len = sum(modalties_dim)
        self.data_label = np.empty((0, 2*self.feature_len+2))
        self.phase = phase
        self.sparse = sparse
        self.sparse_num = sparse_num
        self.argument = argument
        self.perturb_ratio = perturb_ratio
        self.norm_data = norm_data
        self.clip_norm = clip_norm
        self.clip_ranges = clip_ranges or {}
        self.session_names = None if session_names is None else {str(name) for name in session_names}
        self.process_data()

    
    def couple_label_path(self):

        anno = {}
        
        for path, sub_dirs, files in os.walk(self.data_dir):
            session_id = os.path.basename(path)  
            if self.session_names is not None and session_id not in self.session_names:
                continue
            key = "novice_expert;" + session_id  

            novice_path = ""
            expert_path = ""

            for f in files:
                if "novice.engagement.annotation.csv" == f:  
                    novice_path = os.path.join(path, f)
                if "expert.engagement.annotation.csv" == f:  
                    expert_path = os.path.join(path, f)

            
            if novice_path != "":
                anno[key] = [novice_path, expert_path]

        return anno
    
    def augment_labels(self, labels, num_augments=1):
        """Apply light multiplicative label augmentation."""
        augmented_labels = []
        for _ in range(num_augments):
            delta = np.random.uniform(low=-self.perturb_ratio, high=self.perturb_ratio, size=labels.shape)
            augmented = labels * (1 + delta)
            augmented_labels.append(augmented)
        return augmented_labels if num_augments > 1 else augmented_labels[0]

    def split_data_label(self): 
        """Split concatenated pair arrays into fixed temporal windows."""

        if self.clip_norm:
            self.data_label[:, :self.feature_len] = clip_feature_blocks(
                self.data_label[:, :self.feature_len],
                self.modalities,
                self.modalties_dim,
                self.clip_ranges,
            )
            self.data_label[:, self.feature_len:2 * self.feature_len] = (
                clip_feature_blocks(
                    self.data_label[:, self.feature_len:2 * self.feature_len],
                    self.modalities,
                    self.modalties_dim,
                    self.clip_ranges,
                )
            )

        start_data = self.data_label[0]
        end_data = self.data_label[-1]

        if self.norm_data:
            self.data_label[:, 0:88] = np.clip(self.data_label[:, :88], -300, 300)
            self.data_label[:, 88:88+1280] = np.clip(self.data_label[:, 88:88+1280], -2.2, 2.2)
            self.data_label[:, 88+1280:88+1280+512] = np.clip(self.data_label[:, 88+1280:88+1280+512], -1.5, 1.5)
            min_openface = np.min(self.data_label[:, 88+1280+512:self.feature_len], axis=0)
            max_openface = np.max(self.data_label[:, 88+1280+512:self.feature_len], axis=0)
            self.data_label[:, 88+1280+512:self.feature_len] = (self.data_label[:, 88+1280+512:self.feature_len]-min_openface)/(max_openface-min_openface+1e-8)


            self.data_label[:, self.feature_len:self.feature_len+88] = np.clip(self.data_label[:, self.feature_len:88+self.feature_len], -300, 300)
            self.data_label[:, 88+self.feature_len:88+1280+self.feature_len] = np.clip(self.data_label[:, 88+self.feature_len:88+1280+self.feature_len], -2.2, 2.2)
            self.data_label[:, 88+1280+self.feature_len:88+1280+512+self.feature_len] = np.clip(self.data_label[:, 88+1280+self.feature_len:88+1280+512+self.feature_len], -1.5, 1.5)
            min_openface = np.min(self.data_label[:, self.feature_len+88+1280+512:-2], axis=0)
            max_openface = np.max(self.data_label[:, self.feature_len+88+1280+512:-2], axis=0)
            self.data_label[:, 88+1280+512+self.feature_len:-2] = (self.data_label[:, 88+1280+512+self.feature_len:-2]-min_openface)/(max_openface-min_openface+1e-8)


        if self.sparse:
            step = 32*self.sparse_num 
            length = step*3 

            data_label_len = self.data_label.shape[0]
            
            if (data_label_len) % step != 0:
                n_samples = data_label_len // step + 1
            else:
                n_samples = data_label_len // step

            
            for i in range(n_samples):
                start = i * step - step
                end = start + length
                if start < 0:  
                    start_y = np.repeat([start_data], step, axis=0)
                    padded_data_label = np.concatenate((start_y, self.data_label[:end, :]))
                    split_data_label = padded_data_label
                elif end > data_label_len:  
                    pad_length = end - data_label_len
                    end_y = np.repeat([end_data], pad_length, axis=0)
                    padded_data_label = np.concatenate((self.data_label[start:, :], end_y))
                    split_data_label = padded_data_label
                else:
                    split_data_label = self.data_label[start:end, :]

                
                novice_data = split_data_label[:, :self.feature_len]
                expert_data = split_data_label[:, self.feature_len:self.feature_len*2]
                novice_label = split_data_label[:, -2:-1].squeeze()
                expert_label = split_data_label[:, -1:].squeeze()


                if self.argument:
                    novice_label = self.augment_labels(novice_label, num_augments=1)
                    expert_label = self.augment_labels(expert_label, num_augments=1)


                
                self.novice_data.append(novice_data[::self.sparse_num, :])
                self.expert_data.append(expert_data[::self.sparse_num, :])
                self.novice_labels.append(novice_label)
                self.expert_labels.append(expert_label)
        else:
            step = 32 
            length = step*3 

            data_label_len = self.data_label.shape[0]

            
            if (data_label_len) % step != 0:
                n_samples = data_label_len // step + 1
            else:
                n_samples = data_label_len // step

            
            for i in range(n_samples):
                start = i * step - step
                end = start + length
                if start < 0:  
                    zeros_y = np.zeros((step, 2*self.feature_len+2))
                    padded_data_label = np.concatenate((zeros_y, self.data_label[:end, :]))
                    split_data_label = padded_data_label
                elif end > data_label_len:  
                    pad_length = end - data_label_len
                    zeros_y = np.zeros((pad_length, 2*self.feature_len+2))
                    padded_data_label = np.concatenate((self.data_label[start:, :], zeros_y))
                    split_data_label = padded_data_label
                else:
                    split_data_label = self.data_label[start:end, :]

                
                novice_data = split_data_label[:, :self.feature_len]
                expert_data = split_data_label[:, self.feature_len:self.feature_len*2]
                novice_label = split_data_label[:, -2:-1].squeeze()
                expert_label = split_data_label[:, -1:].squeeze()

                if self.argument:
                    novice_label = self.augment_labels(novice_label, num_augments=1)
                    expert_label = self.augment_labels(expert_label, num_augments=1)

                self.novice_data.append(novice_data)
                self.expert_data.append(expert_data)
                self.novice_labels.append(novice_label)
                self.expert_labels.append(expert_label)

    def process_data(self):

        anno_dict = self.couple_label_path()

        
        
        for entry in tqdm(anno_dict, desc="Loading " +self.phase+ " data"):
            self.data_label = np.empty((0, 2*self.feature_len+2)) 
            #4956/2908
            novice_features = {}
            expert_features = {}
            lengths = [] 

            novice_path = anno_dict[entry][0]
            expert_path = anno_dict[entry][1]
            base_path = os.path.dirname(novice_path)

            
            for modality in self.modalities:
                novice_modality_file = os.path.join(base_path, "novice" + modality)
                expert_modality_file = os.path.join(base_path, "expert" + modality)
                if novice_modality_file.endswith(".stream") and expert_modality_file.endswith(".stream"):
                    novice_stream_f = Stream().load(novice_modality_file)
                    expert_stream_f = Stream().load(expert_modality_file)
                    novice_features[modality] = novice_stream_f.data
                    expert_features[modality] = expert_stream_f.data
                    lengths.append(novice_stream_f.data.shape[0])
                    lengths.append(expert_stream_f.data.shape[0])
                elif novice_modality_file.endswith(".npy") and expert_modality_file.endswith(".npy"):
                    novice_npy_f = np.load(novice_modality_file)
                    expert_npy_f = np.load(expert_modality_file)
                    novice_features[modality] = novice_npy_f
                    expert_features[modality] = expert_npy_f
                    lengths.append(novice_npy_f.shape[0])
                    lengths.append(expert_npy_f.shape[0])
                else:
                    raise ValueError(f"Unsupported file format for {novice_modality_file} and {expert_modality_file} !")

            
            with open(novice_path, "r") as f:
                novice_label = np.genfromtxt(f, delimiter="\n", dtype=str)

            with open(expert_path, "r") as f:
                expert_label = np.genfromtxt(f, delimiter="\n", dtype=str)

            
            lengths.append(len(novice_label))
            lengths.append(len(expert_label))

            
            num_samples = min(lengths)

            
            
            novice_values = []

            for label in novice_label:
                if label == '-nan(ind)':
                    novice_values.append(float(0))
                else:
                    try:
                        novice_values.append(float(label))  
                    except ValueError:
                        
                        novice_values.append(0.0)  
            novice_values = np.nan_to_num(novice_values)

            
            expert_values = []

            for label in expert_label:
                if label == '-nan(ind)':
                    expert_values.append(float(0))
                else:
                    try:
                        expert_values.append(float(label))  
                    except ValueError:
                        print(f"Warning: cannot convert '{label}' to float; using 0.0")
                        expert_values.append(0.0)  
            expert_values = np.nan_to_num(expert_values)

            self.data_label = np.zeros((num_samples, 2*self.feature_len+2))
            for i in range(num_samples):
                novice_sample = np.concatenate([np.nan_to_num(novice_features[modality][i]) for modality in self.modalities])
                expert_sample = np.concatenate([np.nan_to_num(expert_features[modality][i]) for modality in self.modalities])
                
                ne_data_label = np.concatenate((novice_sample, expert_sample, [novice_values[i], expert_values[i]]))
                self.data_label[i] = ne_data_label

            self.split_data_label()


            # print(np.array(self.data).shape)
            # print(np.array(self.partner_data).shape)
            # print(np.array(self.labels).shape)


    def __len__(self):
        return len(self.novice_data)

    def __getitem__(self, idx):
        novice_data = torch.from_numpy(self.novice_data[idx]).to(dtype=torch.float32)
        expert_data = torch.from_numpy(self.expert_data[idx]).to(dtype=torch.float32)
        novice_label = torch.from_numpy(self.novice_labels[idx]).to(dtype=torch.float32)
        expert_label = torch.from_numpy(self.expert_labels[idx]).to(dtype=torch.float32)
        return novice_data, novice_label, expert_data, expert_label
