# Demo Results

本目录用于存放smoke test的演示结果。

首次运行pipeline后，以下文件将被生成：

```
demo_results/
├── run_YYYYMMDD_HHMMSS/     # 训练输出
│   ├── config.yaml          # 训练配置
│   ├── best.pth            # 最佳模型checkpoint
│   ├── last_epoch.pth      # 最后epoch checkpoint
│   ├── train_log.json      # 训练日志
│   ├── normalization_stats.npz  # 标准化统计
│   └── tensorboard/        # TensorBoard日志
├── inference/              # 推理输出
│   ├── all_subjects_roi_scores.csv  # 所有被试ROI分数
│   ├── <subject>_roi_scores.csv     # 单个被试ROI分数
│   └── <subject>_vertex_errors.npy  # 顶点级误差
└── evaluation/             # 评估输出（如果有标签）
    ├── eval_report.json    # 评估报告
    ├── roi_statistics.csv  # ROI统计
    └── significant_rois.csv # 显著差异ROI
```

## 运行说明

在Windows上运行smoke test：
```batch
example_run.bat
```

在Linux上运行smoke test：
```bash
bash example_run.sh
```
