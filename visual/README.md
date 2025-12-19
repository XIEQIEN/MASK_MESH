# Masked Mesh AutoEncoder 可视化系统

## 概述

本可视化系统用于展示 Masked Mesh AutoEncoder 的完整处理流程，包括：

1. **原始网格渲染** - 显示输入mesh和每顶点特征
2. **Mask可视化** - 展示50%随机遮蔽的顶点
3. **编码器流程** - 逐层显示卷积和池化操作
4. **瓶颈层** - 展示phenotype拼接
5. **解码器流程** - 逐层显示反池化和卷积
6. **重建误差** - 输入输出差异热力图

## 文件结构

```
visual/
├── __init__.py              # 模块初始化
├── config.yaml              # 可视化配置文件
├── preprocess.py            # 数据预处理与缓存
├── mesh_ops.py              # 网格操作（下采样、池化映射）
├── mesh_layers.py           # 模型层前向推理
├── mesh_render.py           # 3D网格渲染
├── single_sample_runner.py  # 单样本流程运行器
├── assemble_report.py       # 报告生成
├── run_visualization.py     # 主驱动脚本
└── README.md                # 本文档

visual_output/               # 输出目录
└── {sample_id}/             # 每个样本的输出
    ├── step00_原始网格.png
    ├── step01_Mask可视化.png
    ├── ...
    ├── {sample_id}_流程图.png
    ├── {sample_id}_详细报告.pdf
    └── {sample_id}_交互报告.html
```

## 依赖安装

```bash
# 基础依赖
pip install numpy scipy scikit-learn matplotlib pillow pyyaml pandas

# 可选：PyTorch（用于加载预训练模型）
pip install torch

# 可选：交互式3D渲染
pip install pyvista vedo
```

## 快速开始

### 1. 可视化单个样本

```bash
# 使用默认配置
python visual/run_visualization.py --sample 100206

# 指定配置文件
python visual/run_visualization.py --config visual/config.yaml --sample 100206

# 自定义Mask比例
python visual/run_visualization.py --sample 100206 --mask-ratio 0.3
```

### 2. 批量处理

```bash
# 处理前10个样本
python visual/run_visualization.py --batch --max-samples 10

# 处理所有样本
python visual/run_visualization.py --batch
```

### 3. 列出可用样本

```bash
python visual/run_visualization.py --list-samples
```

## 配置说明

编辑 `visual/config.yaml` 来自定义可视化参数：

```yaml
# 数据路径
data:
  npz_dir: "data/processed"
  pooling_maps: "data/processed/pooling_maps_sh.npz"

# 输出设置
output:
  output_dir: "visual_output"
  format: "all"  # 'png', 'pdf', 'html', 'all'
  dpi: 150

# 可视化设置
visualization:
  views: ["lateral_left", "lateral_right", "top"]
  feature_idx: 0  # 0=皮层厚度, 1=脑沟深度, 2=髓鞘, 3=曲率
  colormap:
    feature: "viridis"
    error: "hot"

# 模型参数
model:
  mask_ratio: 0.5
  channels: [16, 32, 64, 128]
```

## Python API 使用

```python
from visual import run_pipeline, assemble_report

# 运行流程
results = run_pipeline(
    sample_npz_path="data/processed/100206.npz",
    pooling_maps_path="data/processed/pooling_maps_sh.npz",
    output_dir="visual_output/100206",
    config={
        'mask_ratio': 0.5,
        'channels': [16, 32, 64, 128],
        'views': ['lateral_left', 'top']
    }
)

# 生成报告
report_files = assemble_report(
    sample_id="100206",
    steps=results['steps'],
    output_dir="visual_output/100206",
    output_format='all'
)
```

## 输出文件说明

### PNG图像
- `step00_原始网格.png` - 原始mesh渲染
- `step01_Mask可视化.png` - Mask顶点高亮
- `step01_MaskToken.png` - Mask Token向量
- `step02_编码器1_卷积.png` - 第一层卷积后特征
- `step03_池化1_聚类.png` - 第一层池化聚类分布
- ...
- `stepXX_重建误差.png` - 最终重建误差热力图

### PDF报告
- 封面页 - 标题和基本信息
- 目录页 - 所有步骤列表
- 步骤详情页 - 每步一页，包含图像和注释

### HTML报告
- 交互式时间线布局
- 点击图片可放大查看
- 响应式设计，支持移动端

## 可视化视角说明

| 视角名称 | 描述 | 俯仰角 | 方位角 |
|---------|------|-------|-------|
| lateral_left | 左侧面 | 0° | -90° |
| lateral_right | 右侧面 | 0° | 90° |
| top | 顶视图 | 90° | 0° |
| bottom | 底视图 | -90° | 0° |
| front | 正面 | 0° | 0° |
| back | 背面 | 0° | 180° |

## 特征通道说明

| 索引 | 特征名称 | 描述 |
|-----|---------|------|
| 0 | 皮层厚度 | Cortical thickness (mm) |
| 1 | 脑沟深度 | Sulcal depth |
| 2 | 髓鞘含量 | Myelin content |
| 3 | 曲率 | Curvature |

## 故障排除

### 问题：找不到样本文件
```
错误: 找不到样本 'XXXXX'
```
解决：
1. 检查 `data/processed/` 目录是否存在样本文件
2. 运行 `--list-samples` 查看可用样本
3. 确认文件名格式（如 `100206.npz`）

### 问题：找不到池化映射
```
错误: 找不到池化映射文件
```
解决：
1. 运行预处理脚本生成池化映射：
   ```bash
   python preprocess/build_pooling_maps.py
   ```
2. 或使用备用文件 `pooling_maps.npz`

### 问题：中文显示乱码
解决：
1. 安装中文字体：SimHei、Microsoft YaHei
2. 或修改 `mesh_render.py` 中的字体设置

### 问题：内存不足
解决：
1. 减少渲染视角数量
2. 降低DPI设置
3. 使用 `max_render_vertices` 限制顶点数

## 扩展开发

### 添加新的渲染视角
在 `mesh_render.py` 中修改 `VIEWS` 字典：

```python
VIEWS = {
    'my_view': {'elev': 45, 'azim': 45, 'name': '我的视角'},
    ...
}
```

### 使用预训练模型
```bash
python visual/run_visualization.py --sample 100206 \
    --use-model --checkpoint outputs/best_model.pt
```

### 自定义颜色映射
在配置文件中修改：
```yaml
visualization:
  colormap:
    feature: "plasma"  # 或 "jet", "coolwarm" 等
    error: "Reds"
```

## 许可证

MIT License

## 联系方式

如有问题，请提交 Issue 或联系开发团队。
