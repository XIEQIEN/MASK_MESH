"""
================================================================================
build_index.py - 构建数据集索引CSV
================================================================================
功能说明：
1. 扫描预处理后的.npz文件
2. 可选合并phenotype信息（年龄、性别等）
3. 生成包含路径和元数据的索引CSV
4. 支持train/val/test随机划分

输出文件：
- dataset_index.csv: 完整数据集索引
- train_index.csv, val_index.csv, test_index.csv: 划分后的索引

CSV列格式：
- subject_id: 被试ID
- npz_path: .npz文件绝对路径
- age: 年龄（如果有phenotype）
- sex: 性别（如果有phenotype）
- group: 分组标签（如果有）
- split: train/val/test

依赖库：
- pandas, numpy, argparse
================================================================================
"""

import os
import argparse
import numpy as np
import pandas as pd
from pathlib import Path


def build_index(npz_dir, phenotype_csv=None, output_dir=None,
                train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    npz_dir = Path(npz_dir)
    output_dir = Path(output_dir) if output_dir else npz_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    npz_files = sorted(npz_dir.glob('*.npz'))
    npz_files = [f for f in npz_files if not f.stem.endswith('_raw')]
    
    if not npz_files:
        print(f"No .npz files found in {npz_dir}")
        return
    
    print(f"Found {len(npz_files)} processed .npz files")
    
    records = []
    for npz_file in npz_files:
        subject_id = npz_file.stem
        
        try:
            data = np.load(npz_file)
            n_vertices = data['vertices'].shape[0]
            n_features = data['features'].shape[0]
            n_rois = int(data['roi_labels'].max())
        except Exception as e:
            print(f"Warning: Could not read {npz_file}: {e}")
            continue
        
        records.append({
            'subject_id': subject_id,
            'npz_path': str(npz_file.absolute()),
            'n_vertices': n_vertices,
            'n_features': n_features,
            'n_rois': n_rois
        })
    
    df = pd.DataFrame(records)
    
    if phenotype_csv and Path(phenotype_csv).exists():
        print(f"Loading phenotype from {phenotype_csv}")
        pheno_df = pd.read_csv(phenotype_csv)
        
        if 'Subject' in pheno_df.columns:
            pheno_df = pheno_df.rename(columns={'Subject': 'subject_id'})
        elif 'SubjectID' in pheno_df.columns:
            pheno_df = pheno_df.rename(columns={'SubjectID': 'subject_id'})
        
        pheno_df['subject_id'] = pheno_df['subject_id'].astype(str)
        df['subject_id'] = df['subject_id'].astype(str)
        
        df = df.merge(pheno_df, on='subject_id', how='left')
        print(f"Merged phenotype data: {len(df)} subjects")
    
    np.random.seed(seed)
    n_total = len(df)
    indices = np.random.permutation(n_total)
    
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    df['split'] = ''
    df.loc[train_indices, 'split'] = 'train'
    df.loc[val_indices, 'split'] = 'val'
    df.loc[test_indices, 'split'] = 'test'
    
    all_index_path = output_dir / 'dataset_index.csv'
    df.to_csv(all_index_path, index=False)
    print(f"Saved: {all_index_path}")
    
    train_df = df[df['split'] == 'train']
    val_df = df[df['split'] == 'val']
    test_df = df[df['split'] == 'test']
    
    train_df.to_csv(output_dir / 'train_index.csv', index=False)
    val_df.to_csv(output_dir / 'val_index.csv', index=False)
    test_df.to_csv(output_dir / 'test_index.csv', index=False)
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_df)} subjects")
    print(f"  Val: {len(val_df)} subjects")
    print(f"  Test: {len(test_df)} subjects")
    
    return df


def main():
    parser = argparse.ArgumentParser(description='Build dataset index CSV')
    parser.add_argument('--npz_dir', type=str, required=True, help='Directory containing .npz files')
    parser.add_argument('--phenotype_csv', type=str, default=None, help='Optional phenotype CSV file')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory (default: same as npz_dir)')
    parser.add_argument('--train_ratio', type=float, default=0.7, help='Train split ratio')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='Validation split ratio')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='Test split ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for splitting')
    args = parser.parse_args()
    
    build_index(
        args.npz_dir,
        phenotype_csv=args.phenotype_csv,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )


if __name__ == '__main__':
    main()
