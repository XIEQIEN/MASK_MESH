# -*- coding: utf-8 -*-
"""
训练脚本
用法: python train.py --config configs/config.yaml
"""
import os
import sys
import json
import yaml
import random
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.mm_ae import MaskedMeshAutoEncoder, build_model
from train.dataset import create_dataloaders, MeshDataset, collate_fn
from torch.utils.data import DataLoader


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def train_epoch(model, train_loader, optimizer, scaler, device, config, epoch):
    model.train()
    total_loss = 0.
    n_batches = 0
    grad_accum = config.get('grad_accumulation_steps', 1)
    use_amp = config.get('use_amp', True)
    
    optimizer.zero_grad()
    for i, batch in enumerate(train_loader):
        feat = batch['features'].to(device)
        phe = batch.get('phenotype')
        if phe is not None:
            phe = phe.to(device)
        
        with autocast(enabled=use_amp):
            out = model(feat, phenotype=phe, return_mask=False)
            loss = model.compute_loss(feat, out['recon'], out['mask'])
            loss = loss / grad_accum
        
        scaler.scale(loss).backward()
        
        if (i + 1) % grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        total_loss += loss.item() * grad_accum
        n_batches += 1
        
        if i % 10 == 0:
            print(f"  Batch {i}/{len(train_loader)}, Loss: {loss.item() * grad_accum:.6f}")
    
    return {'train_loss': total_loss / n_batches}


def validate(model, val_loader, device, config):
    model.eval()
    total_loss = 0.
    n_batches = 0
    use_amp = config.get('use_amp', True)
    
    with torch.no_grad():
        for batch in val_loader:
            feat = batch['features'].to(device)
            phe = batch.get('phenotype')
            if phe is not None:
                phe = phe.to(device)
            with autocast(enabled=use_amp):
                out = model(feat, phenotype=phe, return_mask=False)
                loss = model.compute_loss(feat, out['recon'], out['mask'])
            total_loss += loss.item()
            n_batches += 1
    
    return {'val_loss': total_loss / n_batches if n_batches > 0 else 0.}


def save_checkpoint(model, optimizer, scheduler, scaler, epoch, metrics, config, 
                    output_dir, filename='checkpoint.pth'):
    ckpt = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'scaler_state_dict': scaler.state_dict(),
        'metrics': metrics,
        'config': config
    }
    torch.save(ckpt, output_dir / filename)


def load_checkpoint(ckpt_path, model, optimizer=None, scheduler=None, scaler=None):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(ckpt['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    if scheduler and ckpt.get('scheduler_state_dict'):
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    if scaler and 'scaler_state_dict' in ckpt:
        scaler.load_state_dict(ckpt['scaler_state_dict'])
    return ckpt


def train(config):
    set_seed(config.get('seed', 42))
    
    output_dir = Path(config.get('output_dir', 'outputs'))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = output_dir / f'run_{timestamp}'
    run_dir.mkdir(parents=True, exist_ok=True)
    
    with open(run_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f)
    
    writer = SummaryWriter(run_dir / 'tensorboard')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Memory: {mem:.1f} GB")
    
    # 加载数据
    print("\nLoading data...")
    index_csv = config['data']['index_csv']
    bs = config.get('batch_size', 1)
    nw = config.get('num_workers', 4)
    
    train_ds = MeshDataset(index_csv, split='train', normalize=True)
    feat_mean, feat_std = train_ds.get_normalization_stats()
    np.savez(run_dir / 'normalization_stats.npz', mean=feat_mean, std=feat_std)
    
    val_ds = MeshDataset(index_csv, split='val', normalize=True,
                         feature_mean=feat_mean, feature_std=feat_std)
    
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=nw, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, 
                            num_workers=nw, collate_fn=collate_fn, pin_memory=True)
    
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")
    
    # 构建模型
    print("\nBuilding model...")
    model_cfg = config.get('model', {})
    model = build_model(model_cfg)
    model.load_pooling_maps(config['data']['pooling_maps'])
    model = model.to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params:,}")
    
    # 优化器
    lr = config.get('lr', 1e-4)
    wd = config.get('weight_decay', 1e-4)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    
    max_epochs = config.get('max_epochs', 50)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    scaler = GradScaler(enabled=config.get('use_amp', True))
    
    best_val = float('inf')
    patience = config.get('patience', 8)
    patience_cnt = 0
    train_log = []
    
    print("\nStart training...")
    for ep in range(max_epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {ep+1}/{max_epochs}")
        print('='*50)
        
        train_met = train_epoch(model, train_loader, optimizer, scaler, device, config, ep)
        val_met = validate(model, val_loader, device, config)
        scheduler.step()
        
        cur_lr = scheduler.get_last_lr()[0]
        ep_met = {
            'epoch': ep + 1,
            'train_loss': train_met['train_loss'],
            'val_loss': val_met['val_loss'],
            'lr': cur_lr
        }
        train_log.append(ep_met)
        
        print(f"Train Loss: {train_met['train_loss']:.6f}")
        print(f"Val Loss: {val_met['val_loss']:.6f}")
        print(f"LR: {cur_lr:.2e}")
        
        writer.add_scalar('Loss/train', train_met['train_loss'], ep)
        writer.add_scalar('Loss/val', val_met['val_loss'], ep)
        writer.add_scalar('LR', cur_lr, ep)
        
        save_checkpoint(model, optimizer, scheduler, scaler, ep, ep_met, 
                       config, run_dir, 'last_epoch.pth')
        
        if val_met['val_loss'] < best_val:
            best_val = val_met['val_loss']
            patience_cnt = 0
            save_checkpoint(model, optimizer, scheduler, scaler, ep, ep_met,
                          config, run_dir, 'best.pth')
            print(f"New best! Val: {best_val:.6f}")
        else:
            patience_cnt += 1
            print(f"No improve. Patience: {patience_cnt}/{patience}")
        
        if patience_cnt >= patience:
            print(f"\nEarly stop at ep {ep+1}")
            break
    
    with open(run_dir / 'train_log.json', 'w') as f:
        json.dump(train_log, f, indent=2)
    
    writer.close()
    print(f"\nDone! Best val: {best_val:.6f}")
    print(f"Saved to: {run_dir}")
    return run_dir


def main():
    parser = argparse.ArgumentParser(description='Train Masked Mesh AE')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()
    
    config = load_config(args.config)
    if args.resume:
        config['resume'] = args.resume
    train(config)


if __name__ == '__main__':
    main()
