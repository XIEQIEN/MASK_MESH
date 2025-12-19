# -*- coding: utf-8 -*-
"""
快速验证脚本 - 检查各模块是否正常工作
用法: python smoke_test.py [--quick]
"""
import os
import sys
import argparse
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def test_imports():
    print("\n" + "="*50)
    print("Test 1: Imports")
    print("="*50)
    
    modules = [
        ("model.mm_ae", "MaskedMeshAutoEncoder, build_model"),
        ("train.dataset", "MeshDataset, collate_fn"),
        ("train.train", "train_epoch, validate"),
        ("infer.infer", "infer_subject, infer_subject_roi_conditioned"),
        ("eval.eval", "evaluate_roi_scores, benjamini_hochberg"),
    ]
    
    ok = True
    for mod, items in modules:
        try:
            exec(f"from {mod} import {items}")
            print(f"  OK: {mod}")
        except Exception as e:
            print(f"  FAIL: {mod}: {e}")
            ok = False
    return ok


def test_model_creation():
    print("\n" + "="*50)
    print("Test 2: Model Creation")
    print("="*50)
    
    try:
        import torch
        from model.mm_ae import build_model
        
        cfg = {'in_features': 4, 'channels': [8, 16, 32, 64], 'mask_ratio': 0.5}
        model = build_model(cfg)
        n = sum(p.numel() for p in model.parameters())
        print(f"  OK: {n:,} params")
        
        cfg2 = {'in_features': 4, 'channels': [8, 16, 32, 64], 'mask_ratio': 0.5,
                'use_phenotype': True, 'phenotype_dim': 2}
        model2 = build_model(cfg2)
        print(f"  OK: with phenotype")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def test_forward_pass():
    print("\n" + "="*50)
    print("Test 3: Forward Pass")
    print("="*50)
    
    try:
        import torch
        import numpy as np
        from model.mm_ae import build_model
        
        cfg = {'in_features': 4, 'channels': [8, 16, 32, 64], 'mask_ratio': 0.5,
               'use_phenotype': True, 'phenotype_dim': 2}
        model = build_model(cfg)
        
        pooling = Path("data/processed/pooling_maps.npz")
        if not pooling.exists():
            print(f"  SKIP: pooling maps not found")
            return True
        
        model.load_pooling_maps(str(pooling))
        model.eval()
        
        x = torch.randn(1, 40962, 4)
        pheno = torch.randn(1, 2)
        
        with torch.no_grad():
            result = model(x, phenotype=pheno, mask=None)
        
        print(f"  OK: in={x.shape}, out={result['recon'].shape}, mask={result['mask'].sum().item()}")
        
        # custom mask
        cm = torch.zeros(40962, dtype=torch.bool)
        cm[1000:2000] = True
        with torch.no_grad():
            result2 = model(x, phenotype=pheno, mask=cm)
        print(f"  OK: custom mask")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def test_data_loading():
    print("\n" + "="*50)
    print("Test 4: Data Loading")
    print("="*50)
    
    try:
        import numpy as np
        import pandas as pd
        from train.dataset import MeshDataset
        
        idx = Path("data/processed/dataset_index.csv")
        if not idx.exists():
            print(f"  SKIP: index not found")
            return True
        
        df = pd.read_csv(idx)
        print(f"  OK: {len(df)} subjects")
        
        ds = MeshDataset(str(idx), split='train', normalize=False)
        print(f"  OK: dataset {len(ds)} samples")
        
        if len(ds) > 0:
            s = ds[0]
            print(f"    features: {s['features'].shape}, roi: {s['roi_labels'].shape}")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def test_roi_conditioned_inference():
    print("\n" + "="*50)
    print("Test 5: ROI-Conditioned Inference")
    print("="*50)
    
    try:
        import torch
        import numpy as np
        from model.mm_ae import build_model
        from infer.infer import infer_subject_roi_conditioned
        
        pooling = Path("data/processed/pooling_maps.npz")
        if not pooling.exists():
            print(f"  SKIP: pooling not found")
            return True
        
        cfg = {'in_features': 4, 'channels': [8, 16, 32, 64], 'mask_ratio': 0.5}
        model = build_model(cfg)
        model.load_pooling_maps(str(pooling))
        model.eval()
        
        device = torch.device('cpu')
        model = model.to(device)
        
        nv = 40962
        feat = torch.randn(nv, 4)
        roi = np.zeros(nv, dtype=np.int64)
        for i in range(5):
            roi[i*(nv//5):(i+1)*(nv//5)] = i + 1
        
        scores, errs = infer_subject_roi_conditioned(model, feat, roi, device, use_amp=False)
        print(f"  OK: {len(scores)} ROIs, errors shape {errs.shape}")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def test_evaluation():
    print("\n" + "="*50)
    print("Test 6: Evaluation")
    print("="*50)
    
    try:
        import numpy as np
        from eval.eval import benjamini_hochberg, compute_auc, compute_cohens_d
        
        pvals = np.array([0.01, 0.04, 0.03, 0.002, 0.2])
        adj, sig = benjamini_hochberg(pvals, 0.05)
        print(f"  OK: BH correction, {sig.sum()} significant")
        
        y_true = np.array([0, 0, 1, 1, 1])
        y_score = np.array([0.1, 0.3, 0.6, 0.8, 0.9])
        auc = compute_auc(y_true, y_score)
        print(f"  OK: AUC={auc:.3f}")
        
        g1 = np.array([2.1, 2.3, 2.5, 2.7, 2.9])
        g2 = np.array([3.1, 3.3, 3.5, 3.7, 3.9])
        d = compute_cohens_d(g1, g2)
        print(f"  OK: Cohen's d={d:.3f}")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    
    print("="*50)
    print("Smoke Test")
    print("="*50)
    
    tests = [
        ("Imports", test_imports),
        ("Model Creation", test_model_creation),
        ("Data Loading", test_data_loading),
        ("Evaluation", test_evaluation),
    ]
    
    if not args.quick:
        tests.extend([
            ("Forward Pass", test_forward_pass),
            ("ROI Inference", test_roi_conditioned_inference),
        ])
    
    results = []
    for name, fn in tests:
        try:
            ok = fn()
            results.append((name, ok))
        except Exception as e:
            print(f"  CRASH: {e}")
            results.append((name, False))
    
    print("\n" + "="*50)
    print("Summary")
    print("="*50)
    
    passed = sum(1 for _, p in results if p)
    for name, ok in results:
        print(f"  {'OK' if ok else 'FAIL'}: {name}")
    
    print(f"\n{passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())
