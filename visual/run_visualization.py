# -*- coding: utf-8 -*-
"""
可视化驱动脚本
用法: python visual/run_visualization.py --sample 100206
"""
import os
import sys
import argparse
import yaml
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from visual.single_sample_runner import run_pipeline
from visual.assemble_report import assemble_report


def load_config(config_path=None):
    if config_path is None:
        config_path = PROJECT_ROOT / 'visual' / 'config.yaml'
    
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    return get_default_config()


def get_default_config():
    return {
        'data': {'npz_dir': 'data/processed', 'pooling_maps': 'data/processed/pooling_maps_sh.npz', 'default_sample': '100206'},
        'output': {'output_dir': 'visual_output', 'format': 'all', 'dpi': 150, 'figsize': [15, 5]},
        'visualization': {'views': ['lateral_left', 'lateral_right', 'top'], 'feature_idx': 0, 'colormap': {'feature': 'viridis', 'error': 'hot'}},
        'model': {'mask_ratio': 0.5, 'channels': [16, 32, 64, 128]},
        'advanced': {'seed': 42, 'verbose': True}
    }


def find_sample_file(npz_dir, sample_id):
    npz_dir = Path(PROJECT_ROOT) / npz_dir
    patterns = [f"{sample_id}.npz", f"sub-{sample_id}.npz", f"{sample_id}_*.npz"]
    
    for pat in patterns:
        matches = list(npz_dir.glob(pat))
        if matches:
            return str(matches[0])
    
    for f in npz_dir.rglob("*.npz"):
        if sample_id in f.stem:
            return str(f)
    return None


def list_available_samples(npz_dir):
    npz_dir = Path(PROJECT_ROOT) / npz_dir
    return sorted([f.stem for f in npz_dir.glob("*.npz") if not f.stem.startswith('pooling')])


def run_single_sample(sample_id, config, output_dir=None):
    """运行单样本可视化"""
    data_cfg = config.get('data', {})
    npz_dir = data_cfg.get('npz_dir', 'data/processed')
    pooling_maps = data_cfg.get('pooling_maps', 'data/processed/pooling_maps_sh.npz')
    
    sample_path = find_sample_file(npz_dir, sample_id)
    if not sample_path:
        print(f"找不到样本 {sample_id}")
        return None
    
    pooling_path = str(PROJECT_ROOT / pooling_maps)
    if not os.path.exists(pooling_path):
        alt = str(PROJECT_ROOT / 'data/processed/pooling_maps.npz')
        pooling_path = alt if os.path.exists(alt) else None
        if not pooling_path:
            print(f"找不到pooling文件")
            return None
    
    if output_dir is None:
        output_dir = config.get('output', {}).get('output_dir', 'visual_output')
    output_dir = str(PROJECT_ROOT / output_dir / sample_id)
    
    viz_cfg = config.get('visualization', {})
    model_cfg = config.get('model', {})
    out_cfg = config.get('output', {})
    
    pipeline_cfg = {
        'mask_ratio': model_cfg.get('mask_ratio', 0.5),
        'channels': model_cfg.get('channels', [16, 32, 64, 128]),
        'feature_idx': viz_cfg.get('feature_idx', 0),
        'views': viz_cfg.get('views', ['lateral_left', 'top', 'front']),
        'dpi': out_cfg.get('dpi', 150),
        'figsize': tuple(out_cfg.get('figsize', [15, 5]))
    }
    
    verbose = config.get('advanced', {}).get('verbose', True)
    
    print(f"\n{'='*40}\n处理: {sample_id}\n{'='*40}")
    
    results = run_pipeline(sample_path, pooling_path, output_dir, pipeline_cfg, verbose)
    if results is None:
        return None
    
    report_cfg = config.get('report', {})
    out_fmt = out_cfg.get('format', 'all')
    
    report_files = assemble_report(
        sample_id=sample_id, steps=results['steps'], output_dir=output_dir,
        output_format=out_fmt, title=report_cfg.get('title', f'样本: {sample_id}'),
        dpi=out_cfg.get('dpi', 150)
    )
    results['report_files'] = report_files
    return results


def run_batch(config, max_samples=None, sample_list=None):
    """批量处理"""
    npz_dir = config.get('data', {}).get('npz_dir', 'data/processed')
    samples = sample_list if sample_list else list_available_samples(npz_dir)
    if max_samples:
        samples = samples[:max_samples]
    
    print(f"\n处理 {len(samples)} 个样本")
    
    results = []
    for i, sid in enumerate(samples):
        print(f"\n[{i+1}/{len(samples)}] {sid}")
        try:
            r = run_single_sample(sid, config)
            if r:
                results.append(r)
        except Exception as e:
            print(f"Error: {e}")
    
    # summary
    out_dir = str(PROJECT_ROOT / config.get('output', {}).get('output_dir', 'visual_output'))
    with open(os.path.join(out_dir, 'batch_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f"处理: {len(results)}/{len(samples)}\n")
        f.write(f"时间: {datetime.now()}\n")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='可视化工具')
    parser.add_argument('--config', default=None)
    parser.add_argument('--sample', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--batch', action='store_true')
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--list-samples', action='store_true')
    parser.add_argument('--mask-ratio', type=float, default=None)
    parser.add_argument('--feature-idx', type=int, default=None)
    parser.add_argument('--format', choices=['png', 'pdf', 'html', 'all'], default=None)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    if args.mask_ratio is not None:
        config.setdefault('model', {})['mask_ratio'] = args.mask_ratio
    if args.feature_idx is not None:
        config.setdefault('visualization', {})['feature_idx'] = args.feature_idx
    if args.format:
        config.setdefault('output', {})['format'] = args.format
    if args.quiet:
        config.setdefault('advanced', {})['verbose'] = False
    
    if args.list_samples:
        samples = list_available_samples(config.get('data', {}).get('npz_dir', 'data/processed'))
        print(f"可用样本: {len(samples)}")
        for s in samples:
            print(f"  {s}")
        return
    
    if args.batch:
        run_batch(config, max_samples=args.max_samples)
        return
    
    sample_id = args.sample or config.get('data', {}).get('default_sample', '100206')
    result = run_single_sample(sample_id, config, output_dir=args.output)
    
    if result:
        print("\n完成!")
        for fmt, path in result.get('report_files', {}).items():
            print(f"  [{fmt}] {path}")


if __name__ == '__main__':
    main()
