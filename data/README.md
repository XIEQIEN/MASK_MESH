# Data Directory

本目录用于存放预处理后的数据文件。

## 目录结构

```
data/
├── processed/              # 预处理后的数据
│   ├── raw/               # 原始提取的特征（高分辨率）
│   │   └── <subject>_raw.npz
│   ├── <subject>.npz      # 重采样后的数据（40962顶点）
│   ├── pooling_maps.npz   # 池化/反池化映射
│   ├── dataset_index.csv  # 完整数据集索引
│   ├── train_index.csv    # 训练集索引
│   ├── val_index.csv      # 验证集索引
│   └── test_index.csv     # 测试集索引
└── README.md
```

## NPZ文件格式

每个`<subject>.npz`文件包含：

| 键名 | 形状 | 说明 |
|-----|------|------|
| vertices | (40962, 3) | 顶点坐标 |
| faces | (N, 3) | 三角面片 |
| features | (4, 40962) | 顶点特征 [thickness, sulc, myelin, curvature] |
| roi_labels | (40962,) | ROI标签 |
| n_vertices_left | int | 左半球顶点数 |
| n_vertices_right | int | 右半球顶点数 |

## 池化映射格式

`pooling_maps.npz`包含：

| 键名 | 说明 |
|-----|------|
| n_levels | 池化层数 (4) |
| level_sizes | 各级顶点数 [40962, 20481, 10240, 5120, 2560] |
| adj_indices_0 | 原始网格邻接索引 |
| adj_counts_0 | 原始网格邻居数 |
| pool_indices_{i} | 第i级池化索引 |
| pool_weights_{i} | 第i级池化权重 |
| unpool_indices_{i} | 第i级反池化索引 |
| cluster_centers_{i} | 第i级聚类中心 |
