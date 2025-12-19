# -*- coding: utf-8 -*-
"""
数据集类，从npz加载mesh数据
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class MeshDataset(Dataset):
    """mesh数据集"""
    
    def __init__(self, index_csv, split=None, normalize=True,
                 feature_mean=None, feature_std=None, 
                 load_phenotype=False, phenotype_cols=None):
        self.index_df = pd.read_csv(index_csv)
        if split is not None:
            self.index_df = self.index_df[self.index_df['split'] == split].reset_index(drop=True)
        
        self.normalize = normalize
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self.load_phenotype = load_phenotype
        self.phenotype_cols = phenotype_cols or ['age', 'sex']
        
        if self.normalize and self.feature_mean is None:
            self._compute_norm_stats()
    
    def _compute_norm_stats(self):
        # 只采样部分数据计算统计量
        print("Computing normalization stats...")
        all_feat = []
        n = min(len(self.index_df), 50)
        idx = np.random.choice(len(self.index_df), n, replace=False)
        
        for i in idx:
            npz = self.index_df.iloc[i]['npz_path']
            data = np.load(npz)
            all_feat.append(data['features'])
        
        all_feat = np.concatenate(all_feat, axis=1)
        self.feature_mean = all_feat.mean(axis=1, keepdims=True)
        self.feature_std = all_feat.std(axis=1, keepdims=True)
        self.feature_std = np.clip(self.feature_std, 1e-6, None)  # 避免除0
        
        print(f"mean: {self.feature_mean.flatten()}")
        print(f"std: {self.feature_std.flatten()}")
    
    def __len__(self):
        return len(self.index_df)
    
    def __getitem__(self, idx):
        row = self.index_df.iloc[idx]
        data = np.load(row['npz_path'])
        
        feat = data['features'].astype(np.float32)
        roi = data['roi_labels'].astype(np.int64)
        
        if self.normalize and self.feature_mean is not None:
            feat = (feat - self.feature_mean) / self.feature_std
        feat = feat.T  # [nv, nf]
        
        result = {
            'features': torch.from_numpy(feat),
            'roi_labels': torch.from_numpy(roi),
            'subject_id': row['subject_id'],
            'npz_path': row['npz_path']
        }
        
        if self.load_phenotype:
            phe = []
            for col in self.phenotype_cols:
                val = row.get(col, 0.)
                if pd.isna(val):
                    val = 0.
                phe.append(float(val))
            result['phenotype'] = torch.tensor(phe, dtype=torch.float32)
        
        return result
    
    def get_normalization_stats(self):
        return self.feature_mean, self.feature_std


def collate_fn(batch):
    feat = torch.stack([x['features'] for x in batch], dim=0)
    roi = torch.stack([x['roi_labels'] for x in batch], dim=0)
    subj = [x['subject_id'] for x in batch]
    paths = [x['npz_path'] for x in batch]
    
    result = {
        'features': feat,
        'roi_labels': roi,
        'subject_ids': subj,
        'npz_paths': paths
    }
    if 'phenotype' in batch[0]:
        result['phenotype'] = torch.stack([x['phenotype'] for x in batch], dim=0)
    return result


def create_dataloaders(index_csv, batch_size=1, num_workers=4, normalize=True,
                       load_phenotype=False, phenotype_cols=None):
    train_ds = MeshDataset(index_csv, split='train', normalize=normalize,
                           load_phenotype=load_phenotype, phenotype_cols=phenotype_cols)
    mean, std = train_ds.get_normalization_stats()
    
    val_ds = MeshDataset(index_csv, split='val', normalize=normalize,
                         feature_mean=mean, feature_std=std,
                         load_phenotype=load_phenotype, phenotype_cols=phenotype_cols)
    test_ds = MeshDataset(index_csv, split='test', normalize=normalize,
                          feature_mean=mean, feature_std=std,
                          load_phenotype=load_phenotype, phenotype_cols=phenotype_cols)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    
    return train_loader, val_loader, test_loader, (mean, std)
