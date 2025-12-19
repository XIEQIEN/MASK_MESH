# -*- coding: utf-8 -*-
"""
评估脚本 - 计算ROI异常分数的统计差异
用法: python eval.py --scores_csv results/roi_scores.csv --labels_csv labels.csv
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from scipy import stats
from scipy.stats import f_oneway, ttest_ind, mannwhitneyu


def benjamini_hochberg(pvals, alpha=0.05):
    """BH校正"""
    n = len(pvals)
    idx = np.argsort(pvals)
    sorted_p = pvals[idx]
    
    adj = np.zeros(n)
    for i in range(n):
        adj[i] = sorted_p[i] * n / (i + 1)
    
    for i in range(n - 2, -1, -1):
        adj[i] = min(adj[i], adj[i + 1])
    adj = np.clip(adj, 0, 1)
    
    final = np.zeros(n)
    final[idx] = adj
    return final, final < alpha


def compute_auc(y_true, y_score):
    try:
        from sklearn.metrics import roc_auc_score
        return roc_auc_score(y_true, y_score)
    except:
        # 手动计算
        n_pos = np.sum(y_true == 1)
        n_neg = np.sum(y_true == 0)
        if n_pos == 0 or n_neg == 0:
            return 0.5
        pos_s = y_score[y_true == 1]
        neg_s = y_score[y_true == 0]
        auc = 0.
        for ps in pos_s:
            auc += np.sum(ps > neg_s) + 0.5 * np.sum(ps == neg_s)
        return auc / (n_pos * n_neg)


def compute_precision_recall(y_true, y_score, threshold=None):
    if threshold is None:
        threshold = np.median(y_score)
    y_pred = (y_score >= threshold).astype(int)
    
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2*prec*rec / (prec + rec) if (prec + rec) > 0 else 0
    
    return {'precision': prec, 'recall': rec, 'f1': f1, 'threshold': threshold}


def compute_eta_squared(df, group_col='group', val_col='mean_l1'):
    """Eta^2 效应量"""
    grand_mean = df[val_col].mean()
    ss_total = ((df[val_col] - grand_mean) ** 2).sum()
    if ss_total == 0:
        return 0.
    
    grp = df.groupby(group_col)[val_col].agg(['mean', 'count'])
    ss_between = ((grp['mean'] - grand_mean) ** 2 * grp['count']).sum()
    return float(ss_between / ss_total)


def compute_cohens_d(g1, g2):
    """Cohen's d"""
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return 0.
    
    var1 = g1.var(ddof=1)
    var2 = g2.var(ddof=1)
    pooled = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1 + n2 - 2))
    
    if pooled == 0:
        return 0.
    return (g1.mean() - g2.mean()) / pooled


def evaluate_roi_scores(scores_csv, labels_csv=None, output_dir=None,
                         label_column='group', alpha=0.05):
    """主评估函数"""
    scores_df = pd.read_csv(scores_csv)
    print(f"Loaded: {len(scores_df)} rows, {scores_df['subject_id'].nunique()} subjects")
    
    labels_df = None
    if labels_csv and Path(labels_csv).exists():
        labels_df = pd.read_csv(labels_csv)
        # 处理不同的subject列名
        for col in ['Subject', 'SubjectID']:
            if col in labels_df.columns:
                labels_df = labels_df.rename(columns={col: 'subject_id'})
                break
        labels_df['subject_id'] = labels_df['subject_id'].astype(str)
        scores_df['subject_id'] = scores_df['subject_id'].astype(str)
        scores_df = scores_df.merge(labels_df[['subject_id', label_column]], on='subject_id', how='left')
        print(f"Groups: {scores_df[label_column].unique()}")
    
    output_dir = Path(output_dir) if output_dir else Path('.')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    roi_stats = []
    unique_rois = scores_df['roi_id'].unique()
    
    for roi_id in unique_rois:
        roi_data = scores_df[scores_df['roi_id'] == roi_id]
        roi_name = roi_data['roi_name'].iloc[0] if 'roi_name' in roi_data.columns else f'ROI_{roi_id}'
        
        rec = {
            'roi_id': int(roi_id),
            'roi_name': roi_name,
            'n_subjects': len(roi_data),
            'mean_l1_mean': roi_data['mean_l1'].mean(),
            'mean_l1_std': roi_data['mean_l1'].std(),
            'median_l1_mean': roi_data['median_l1'].mean(),
        }
        
        # 组间比较
        if labels_df is not None and label_column in roi_data.columns:
            groups = roi_data[label_column].dropna().unique()
            
            if len(groups) == 2:
                g1, g2 = groups[0], groups[1]
                s1 = roi_data[roi_data[label_column] == g1]['mean_l1'].values
                s2 = roi_data[roi_data[label_column] == g2]['mean_l1'].values
                
                if len(s1) > 1 and len(s2) > 1:
                    t_stat, t_p = ttest_ind(s1, s2)
                    u_stat, u_p = mannwhitneyu(s1, s2, alternative='two-sided')
                    
                    rec['ttest_stat'] = t_stat
                    rec['ttest_pval'] = t_p
                    rec['mannwhitney_stat'] = u_stat
                    rec['mannwhitney_pval'] = u_p
                    rec[f'{g1}_mean'] = s1.mean()
                    rec[f'{g2}_mean'] = s2.mean()
                    rec['effect_size_cohens_d'] = compute_cohens_d(s1, s2)
                    
                    roi_grp = roi_data[[label_column, 'mean_l1']].dropna()
                    rec['effect_size_eta_squared'] = compute_eta_squared(roi_grp, label_column, 'mean_l1')
                    
                    # AUC
                    y_true = (roi_data[label_column] == g2).astype(int).values
                    y_score = roi_data['mean_l1'].values
                    mask = ~np.isnan(y_true) & ~np.isnan(y_score)
                    if mask.sum() > 0:
                        rec['auc'] = compute_auc(y_true[mask], y_score[mask])
                        
            elif len(groups) > 2:
                gdata = [roi_data[roi_data[label_column] == g]['mean_l1'].values for g in groups]
                gdata = [g for g in gdata if len(g) > 1]
                if len(gdata) >= 2:
                    f_stat, f_p = f_oneway(*gdata)
                    rec['anova_f'] = f_stat
                    rec['anova_pval'] = f_p
        
        roi_stats.append(rec)
    
    stats_df = pd.DataFrame(roi_stats)
    
    # BH校正
    if 'ttest_pval' in stats_df.columns:
        pvals = stats_df['ttest_pval'].dropna().values
        if len(pvals) > 0:
            adj_p, sig = benjamini_hochberg(pvals, alpha)
            stats_df.loc[stats_df['ttest_pval'].notna(), 'ttest_pval_bh'] = adj_p
            stats_df.loc[stats_df['ttest_pval'].notna(), 'significant_bh'] = sig
    
    if 'anova_pval' in stats_df.columns:
        pvals = stats_df['anova_pval'].dropna().values
        if len(pvals) > 0:
            adj_p, sig = benjamini_hochberg(pvals, alpha)
            stats_df.loc[stats_df['anova_pval'].notna(), 'anova_pval_bh'] = adj_p
            stats_df.loc[stats_df['anova_pval'].notna(), 'anova_significant_bh'] = sig
    
    # 保存结果
    stats_df.to_csv(output_dir / 'roi_statistics.csv', index=False)
    
    if 'significant_bh' in stats_df.columns:
        sig_df = stats_df[stats_df['significant_bh'] == True]
        sig_df.to_csv(output_dir / 'significant_rois.csv', index=False)
        print(f"Significant ROIs: {len(sig_df)}")
    
    # 生成报告
    report = {
        'n_subjects': int(scores_df['subject_id'].nunique()),
        'n_rois': int(len(unique_rois)),
        'alpha': alpha,
        'summary': {
            'mean_l1_overall': float(scores_df['mean_l1'].mean()),
            'std_l1_overall': float(scores_df['mean_l1'].std()),
        }
    }
    
    if 'auc' in stats_df.columns:
        report['summary']['mean_auc'] = float(stats_df['auc'].mean())
        report['summary']['max_auc'] = float(stats_df['auc'].max())
    
    if 'significant_bh' in stats_df.columns:
        report['summary']['n_significant_rois_bh'] = int(stats_df['significant_bh'].sum())
    
    if labels_df is not None and label_column in scores_df.columns:
        groups = scores_df[label_column].dropna().unique()
        report['groups'] = list(groups)
        for g in groups:
            report['summary'][f'{g}_mean_l1'] = float(scores_df[scores_df[label_column] == g]['mean_l1'].mean())
    
    with open(output_dir / 'eval_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n{'='*40}\nSummary: {report['n_subjects']} subjects, {report['n_rois']} ROIs")
    print(f"Mean L1: {report['summary']['mean_l1_overall']:.6f}")
    
    return report


def main():
    parser = argparse.ArgumentParser(description='Evaluate ROI scores')
    parser.add_argument('--scores_csv', required=True)
    parser.add_argument('--labels_csv', default=None)
    parser.add_argument('--output_dir', default='eval_results')
    parser.add_argument('--label_column', default='group')
    parser.add_argument('--alpha', type=float, default=0.05)
    args = parser.parse_args()
    
    evaluate_roi_scores(args.scores_csv, args.labels_csv, args.output_dir,
                        args.label_column, args.alpha)


if __name__ == '__main__':
    main()
