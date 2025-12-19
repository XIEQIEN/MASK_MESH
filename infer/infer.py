# -*- coding: utf-8 -*-
"""
推理脚本 - ROI anomaly score计算
支持ROI-conditioned和随机采样两种模式
"""
import os
import sys
import json
import yaml
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import autocast

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.mm_ae import MaskedMeshAutoEncoder, build_model


# HCP MMP1.0 parcellation ROI名称
ROI_NAMES = {
    1: 'L_V1', 2: 'L_MST', 3: 'L_V6', 4: 'L_V2', 5: 'L_V3', 6: 'L_V4', 7: 'L_V8',
    8: 'L_4', 9: 'L_3b', 10: 'L_FEF', 11: 'L_PEF', 12: 'L_55b', 13: 'L_V3A',
    14: 'L_RSC', 15: 'L_POS2', 16: 'L_V7', 17: 'L_IPS1', 18: 'L_FFC', 19: 'L_V3B',
    20: 'L_LO1', 21: 'L_LO2', 22: 'L_PIT', 23: 'L_MT', 24: 'L_A1', 25: 'L_PSL',
    26: 'L_SFL', 27: 'L_PCV', 28: 'L_STV', 29: 'L_7Pm', 30: 'L_7m', 31: 'L_POS1',
    32: 'L_23d', 33: 'L_v23ab', 34: 'L_d23ab', 35: 'L_31pv', 36: 'L_5m', 37: 'L_5mv',
    38: 'L_23c', 39: 'L_5L', 40: 'L_24dd', 41: 'L_24dv', 42: 'L_7AL', 43: 'L_SCEF',
    44: 'L_6ma', 45: 'L_7Am', 46: 'L_7Pl', 47: 'L_7PC', 48: 'L_LIPv', 49: 'L_VIP',
    50: 'L_MIP', 51: 'L_1', 52: 'L_2', 53: 'L_3a', 54: 'L_6d', 55: 'L_6mp', 56: 'L_6v',
    57: 'L_p24pr', 58: 'L_33pr', 59: 'L_a24pr', 60: 'L_p32pr', 61: 'L_a24', 62: 'L_d32',
    63: 'L_8BM', 64: 'L_p32', 65: 'L_10r', 66: 'L_47m', 67: 'L_8Av', 68: 'L_8Ad',
    69: 'L_9m', 70: 'L_8BL', 71: 'L_9p', 72: 'L_10d', 73: 'L_8C', 74: 'L_44', 75: 'L_45',
    76: 'L_47l', 77: 'L_a47r', 78: 'L_6r', 79: 'L_IFJa', 80: 'L_IFJp', 81: 'L_IFSp',
    82: 'L_IFSa', 83: 'L_p9-46v', 84: 'L_46', 85: 'L_a9-46v', 86: 'L_9-46d', 87: 'L_9a',
    88: 'L_10v', 89: 'L_a10p', 90: 'L_10pp', 91: 'L_11l', 92: 'L_13l', 93: 'L_OFC',
    94: 'L_47s', 95: 'L_LIPd', 96: 'L_6a', 97: 'L_i6-8', 98: 'L_s6-8', 99: 'L_43',
    100: 'L_OP4', 101: 'L_OP1', 102: 'L_OP2-3', 103: 'L_52', 104: 'L_RI', 105: 'L_PFcm',
    106: 'L_PoI2', 107: 'L_TA2', 108: 'L_FOP4', 109: 'L_MI', 110: 'L_Pir', 111: 'L_AVI',
    112: 'L_AAIC', 113: 'L_FOP1', 114: 'L_FOP3', 115: 'L_FOP2', 116: 'L_PFt',
    117: 'L_AIP', 118: 'L_EC', 119: 'L_PreS', 120: 'L_H', 121: 'L_ProS', 122: 'L_PeEc',
    123: 'L_STGa', 124: 'L_PBelt', 125: 'L_A5', 126: 'L_PHA1', 127: 'L_PHA3',
    128: 'L_STSda', 129: 'L_STSdp', 130: 'L_STSvp', 131: 'L_TGd', 132: 'L_TE1a',
    133: 'L_TE1p', 134: 'L_TE2a', 135: 'L_TF', 136: 'L_TE2p', 137: 'L_PHT', 138: 'L_PH',
    139: 'L_TPOJ1', 140: 'L_TPOJ2', 141: 'L_TPOJ3', 142: 'L_DVT', 143: 'L_PGp',
    144: 'L_IP2', 145: 'L_IP1', 146: 'L_IP0', 147: 'L_PFop', 148: 'L_PF', 149: 'L_PFm',
    150: 'L_PGi', 151: 'L_PGs', 152: 'L_V6A', 153: 'L_VMV1', 154: 'L_VMV3',
    155: 'L_PHA2', 156: 'L_V4t', 157: 'L_FST', 158: 'L_V3CD', 159: 'L_LO3',
    160: 'L_VMV2', 161: 'L_31pd', 162: 'L_31a', 163: 'L_VVC', 164: 'L_25', 165: 'L_s32',
    166: 'L_pOFC', 167: 'L_PoI1', 168: 'L_Ig', 169: 'L_FOP5', 170: 'L_p10p',
    171: 'L_p47r', 172: 'L_TGv', 173: 'L_MBelt', 174: 'L_LBelt', 175: 'L_A4',
    176: 'L_STSva', 177: 'L_TE1m', 178: 'L_PI', 179: 'L_a32pr', 180: 'L_p24',
}


def load_model_from_checkpoint(ckpt_path, pooling_path, device):
    """加载checkpoint"""
    ckpt = torch.load(ckpt_path, map_location='cpu')
    cfg = ckpt.get('config', {})
    model = build_model(cfg.get('model', {}))
    model.load_state_dict(ckpt['model_state_dict'])
    model.load_pooling_maps(pooling_path)
    model = model.to(device)
    model.eval()
    return model, cfg


def load_subject_data(npz_path, norm_stats_path=None):
    """加载subject数据"""
    data = np.load(npz_path)
    feat = data['features'].astype(np.float32)
    roi = data['roi_labels'].astype(np.int64)
    verts = data['vertices'].astype(np.float32) if 'vertices' in data else None
    
    if norm_stats_path and Path(norm_stats_path).exists():
        stats = np.load(norm_stats_path)
        feat = (feat - stats['mean']) / stats['std']
    
    feat = feat.T
    return {'features': feat, 'roi_labels': roi, 'vertices': verts, 'raw_features': data['features'].T}


def infer_subject(model, features, device, n_samples=10, use_amp=True):
    """随机采样推理"""
    nv, nf = features.shape
    features = features.unsqueeze(0).to(device)
    
    all_errors = torch.zeros(nv, nf, device=device)
    all_counts = torch.zeros(nv, device=device)
    
    with torch.no_grad():
        for _ in range(n_samples):
            with autocast(enabled=use_amp):
                result = model(features, phenotype=None, mask=None, return_mask=False)
                recon = result['recon'].squeeze(0)
                mask = result['mask']
            errors = torch.abs(features.squeeze(0) - recon)
            all_errors[mask] += errors[mask]
            all_counts[mask] += 1
    
    all_counts = all_counts.clamp(min=1)
    mean_errors = all_errors.sum(dim=1) / (all_counts * nf)
    return mean_errors.cpu().numpy()


def infer_subject_roi_conditioned(model, features, roi_labels, device,
                                   phenotype=None, use_amp=True, aggregation='mean'):
    """ROI-conditioned推理 - 每个ROI单独mask后重建"""
    nv, nf = features.shape
    features = features.unsqueeze(0).to(device)
    
    if phenotype is not None:
        phenotype = phenotype.unsqueeze(0).to(device)
    
    unique_rois = np.unique(roi_labels)
    unique_rois = unique_rois[unique_rois > 0]
    
    roi_scores = {}
    vertex_errors = np.zeros(nv, dtype=np.float32)
    
    model.eval()
    with torch.no_grad():
        for roi_id in unique_rois:
            roi_mask = torch.from_numpy(roi_labels == roi_id).bool().to(device)
            if not roi_mask.any():
                continue
            
            with autocast(enabled=use_amp):
                result = model(features, phenotype=phenotype, mask=roi_mask, return_mask=False)
                recon = result['recon'].squeeze(0)
            
            roi_idx = roi_mask.cpu().numpy()
            errors = torch.abs(features.squeeze(0) - recon)
            roi_vertex_errors = errors[roi_mask].mean(dim=1)
            roi_errors_np = roi_vertex_errors.cpu().numpy()
            
            # 聚合
            if aggregation == 'mean':
                roi_score = float(roi_errors_np.mean())
            elif aggregation == 'trimmed_mean':
                if len(roi_errors_np) > 20:
                    lo, hi = np.percentile(roi_errors_np, [5, 95])
                    trimmed = roi_errors_np[(roi_errors_np >= lo) & (roi_errors_np <= hi)]
                    roi_score = float(trimmed.mean()) if len(trimmed) > 0 else float(roi_errors_np.mean())
                else:
                    roi_score = float(roi_errors_np.mean())
            elif aggregation == 'median':
                roi_score = float(np.median(roi_errors_np))
            else:
                roi_score = float(roi_errors_np.mean())
            
            roi_scores[int(roi_id)] = roi_score
            vertex_errors[roi_idx] = roi_errors_np
    
    return roi_scores, vertex_errors


def aggregate_roi_scores(vertex_errors, roi_labels, subject_id):
    """聚合ROI分数"""
    unique_rois = np.unique(roi_labels)
    unique_rois = unique_rois[unique_rois > 0]
    records = []
    for roi_id in unique_rois:
        roi_mask = roi_labels == roi_id
        roi_errs = vertex_errors[roi_mask]
        if len(roi_errs) == 0:
            continue
        roi_name = ROI_NAMES.get(int(roi_id), f'ROI_{roi_id}')
        records.append({
            'subject_id': subject_id,
            'roi_id': int(roi_id),
            'roi_name': roi_name,
            'mean_l1': float(roi_errs.mean()),
            'median_l1': float(np.median(roi_errs)),
            'std_l1': float(roi_errs.std()),
            'n_vertices': int(len(roi_errs))
        })
    return pd.DataFrame(records)


def save_vertex_errors_gii(vertex_errors, output_path, n_vertices_left=None):
    """保存GIFTI格式的顶点误差"""
    try:
        import nibabel as nib
        if n_vertices_left is None:
            n_vertices_left = len(vertex_errors) // 2
        
        left_err = vertex_errors[:n_vertices_left]
        right_err = vertex_errors[n_vertices_left:]
        
        left_darray = nib.gifti.GiftiDataArray(data=left_err.astype(np.float32), intent='NIFTI_INTENT_SHAPE')
        left_gii = nib.gifti.GiftiImage(darrays=[left_darray])
        nib.save(left_gii, output_path.replace('.gii', '.L.gii'))
        
        right_darray = nib.gifti.GiftiDataArray(
            data=right_err.astype(np.float32), intent='NIFTI_INTENT_SHAPE')
        right_gii = nib.gifti.GiftiImage(darrays=[right_darray])
        nib.save(right_gii, output_path.replace('.gii', '.R.gii'))
        return True
    except ImportError:
        print("nibabel not available")
        return False
    except Exception as e:
        print(f"Error saving GIFTI: {e}")
        return False


def infer_all(checkpoint_path, pooling_maps_path, npz_dir, output_dir,
              norm_stats_path=None, subjects=None, n_samples=10, save_gii=False,
              use_amp=True, use_roi_conditioned=True, aggregation='mean'):
    """对所有subjects进行推理"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    model, cfg = load_model_from_checkpoint(checkpoint_path, pooling_maps_path, device)
    print(f"Model loaded, {'ROI-conditioned' if use_roi_conditioned else 'random sampling'} mode")
    
    npz_dir = Path(npz_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if subjects:
        npz_files = [npz_dir / f"{s}.npz" for s in subjects]
        npz_files = [f for f in npz_files if f.exists()]
    else:
        npz_files = [f for f in npz_dir.glob('*.npz') if not f.stem.endswith('_raw')]
    
    print(f"Processing {len(npz_files)} subjects...")
    all_roi_scores = []
    
    for npz_file in npz_files:
        subj_id = npz_file.stem
        print(f"\n{'='*30}\n{subj_id}")
        
        try:
            data = load_subject_data(str(npz_file), norm_stats_path)
            features = torch.from_numpy(data['features'])
            roi_labels = data['roi_labels']
            
            if use_roi_conditioned:
                roi_dict, vertex_errors = infer_subject_roi_conditioned(
                    model, features, roi_labels, device,
                    phenotype=None, use_amp=use_amp, aggregation=aggregation)
                records = []
                for rid, score in roi_dict.items():
                    roi_name = ROI_NAMES.get(int(rid), f'ROI_{rid}')
                    m = roi_labels == rid
                    records.append({
                        'subject_id': subj_id, 'roi_id': int(rid), 'roi_name': roi_name,
                        'mean_l1': score,
                        'median_l1': float(np.median(vertex_errors[m])) if m.any() else 0.,
                        'std_l1': float(vertex_errors[m].std()) if m.any() else 0.,
                        'n_vertices': int(m.sum())
                    })
                roi_scores = pd.DataFrame(records)
            else:
                vertex_errors = infer_subject(model, features, device, n_samples, use_amp)
                roi_scores = aggregate_roi_scores(vertex_errors, roi_labels, subj_id)
            
            all_roi_scores.append(roi_scores)
            roi_scores.to_csv(output_dir / f"{subj_id}_roi_scores.csv", index=False)
            np.save(output_dir / f"{subj_id}_vertex_errors.npy", vertex_errors)
            
            if save_gii:
                save_vertex_errors_gii(vertex_errors, str(output_dir / f"{subj_id}_vertex_errors.gii"))
            
            print(f"  Mean L1: {vertex_errors.mean():.6f}, ROIs: {len(roi_scores)}")
            
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
    
    if all_roi_scores:
        combined = pd.concat(all_roi_scores, ignore_index=True)
        combined.to_csv(output_dir / 'all_subjects_roi_scores.csv', index=False)
    
    print(f"\nDone! Results: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Inference')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--pooling_maps', required=True)
    parser.add_argument('--npz_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--norm_stats', default=None)
    parser.add_argument('--subjects', nargs='+', default=None)
    parser.add_argument('--n_samples', type=int, default=10)
    parser.add_argument('--save_gii', action='store_true')
    parser.add_argument('--no_amp', action='store_true')
    parser.add_argument('--no_roi_conditioned', action='store_true')
    parser.add_argument('--aggregation', default='mean', choices=['mean', 'trimmed_mean', 'median'])
    args = parser.parse_args()
    
    infer_all(args.checkpoint, args.pooling_maps, args.npz_dir, args.output_dir,
              args.norm_stats, args.subjects, args.n_samples, args.save_gii,
              not args.no_amp, not args.no_roi_conditioned, args.aggregation)


if __name__ == '__main__':
    main()
