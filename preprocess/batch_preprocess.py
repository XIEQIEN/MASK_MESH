# -*- coding: utf-8 -*-
"""
批量预处理HCP数据
用法: python preprocess/batch_preprocess.py --data_root E:/HCP_new_data --output_dir data/processed_full
"""
import os
import sys
import json
import argparse
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocess.extract_features import extract_subject_data
from preprocess.resample_to_40962 import resample_subject


def get_all_subjects(data_root):
    subjects = []
    for item in os.listdir(data_root):
        if os.path.isdir(os.path.join(data_root, item)) and item.isdigit():
            subjects.append(item)
    return sorted(subjects)


def get_processed_subjects(output_dir):
    """获取已处理的被试"""
    processed = set()
    for f in Path(output_dir).glob("*.npz"):
        if not f.name.endswith("_raw.npz") and f.name not in ["pooling_maps.npz", "pooling_maps_sh.npz"]:
            if f.stem.isdigit():
                processed.add(f.stem)
    return processed


def process_single_subject(args):
    data_root, subj_id, raw_dir, output_dir, icosphere_path = args
    
    try:
        raw_npz = Path(raw_dir) / f"{subj_id}_raw.npz"
        if not raw_npz.exists():
            result = extract_subject_data(data_root, subj_id, raw_dir)
            if result is None:
                return {'subject_id': subj_id, 'status': 'failed', 'error': 'extraction failed'}
        
        output_npz = Path(output_dir) / f"{subj_id}.npz"
        if not output_npz.exists():
            resample_subject(str(raw_npz), str(output_npz))
        
        return {'subject_id': subj_id, 'status': 'success'}
        
    except Exception as e:
        import traceback
        return {'subject_id': subj_id, 'status': 'failed', 'error': traceback.format_exc()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='E:/HCP_new_data')
    parser.add_argument('--output_dir', default='data/processed_full')
    parser.add_argument('--n_workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true', default=True)
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    raw_dir = output_dir / 'raw'
    
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    all_subjects = get_all_subjects(data_root)
    print(f"Found {len(all_subjects)} subjects")
    
    if args.resume:
        processed = get_processed_subjects(output_dir)
        remaining = [s for s in all_subjects if s not in processed]
        print(f"Processed: {len(processed)}, remaining: {len(remaining)}")
    else:
        remaining = all_subjects
    
    if args.limit:
        remaining = remaining[:args.limit]
    
    if not remaining:
        print("All done!")
        return
    
    icosphere_path = Path(__file__).parent / 'cache' / 'icosphere_40962.npz'
    if not icosphere_path.exists():
        print(f"Error: icosphere not found at {icosphere_path}")
        return
    
    print(f"\nProcessing {len(remaining)} subjects, workers={args.n_workers}")
    
    start_time = time.time()
    success_count = 0
    fail_count = 0
    
    process_args = [
        (str(data_root), subj, str(raw_dir), str(output_dir), str(icosphere_path))
        for subj in remaining
    ]
    
    if args.n_workers == 1:
        for i, pargs in enumerate(process_args):
            result = process_single_subject(pargs)
            if result['status'] == 'success':
                success_count += 1
                print(f"[{i+1}/{len(remaining)}] {result['subject_id']}: OK")
            else:
                fail_count += 1
                print(f"[{i+1}/{len(remaining)}] {result['subject_id']}: FAIL")
    else:
        with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
            futures = {executor.submit(process_single_subject, p): p[1] for p in process_args}
            for i, future in enumerate(as_completed(futures)):
                result = future.result()
                status = "OK" if result['status'] == 'success' else "FAIL"
                print(f"[{i+1}/{len(remaining)}] {result['subject_id']}: {status}")
                if result['status'] == 'success':
                    success_count += 1
                else:
                    fail_count += 1
    
    elapsed = time.time() - start_time
    print(f"\nDone! {success_count} success, {fail_count} failed, {elapsed/60:.1f} min")
    
    # save report
    report = {
        'total': len(all_subjects),
        'success': success_count,
        'failed': fail_count,
        'elapsed_sec': elapsed
    }
    with open(output_dir / 'batch_report.json', 'w') as f:
        json.dump(report, f, indent=2)


if __name__ == '__main__':
    main()
