
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize, ListedColormap
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from typing import Dict, List, Tuple, Optional, Union
import matplotlib
matplotlib.use('Agg')  # 无头模式

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


# 预定义视角
VIEWS = {
    'lateral_left': {'elev': 0, 'azim': -90, 'name': '左侧面'},
    'lateral_right': {'elev': 0, 'azim': 90, 'name': '右侧面'},
    'top': {'elev': 90, 'azim': 0, 'name': '顶视图'},
    'bottom': {'elev': -90, 'azim': 0, 'name': '底视图'},
    'front': {'elev': 0, 'azim': 0, 'name': '正面'},
    'back': {'elev': 0, 'azim': 180, 'name': '背面'},
}


def render_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    features: np.ndarray = None,
    title: str = "网格可视化",
    savepath: str = None,
    views: List[str] = ['lateral_left', 'top', 'front'],
    cmap: str = 'viridis',
    feature_name: str = '特征值',
    figsize: Tuple[int, int] = (15, 5),
    dpi: int = 150,
    show_colorbar: bool = True,
    alpha: float = 1.0,
    annotations: Dict = None
) -> plt.Figure:
    """
    渲染网格并按特征着色
    
    Args:
        vertices: (V, 3) 顶点坐标
        faces: (F, 3) 面索引
        features: (V,) 每顶点特征值（用于着色）
        title: 图像标题
        savepath: 保存路径（可选）
        views: 视角列表
        cmap: 颜色映射
        feature_name: 特征名称（用于colorbar）
        figsize: 图像大小
        dpi: 分辨率
        show_colorbar: 是否显示colorbar
        alpha: 透明度
        annotations: 额外注释信息
        
    Returns:
        matplotlib Figure对象
    """
    n_views = len(views)
    fig = plt.figure(figsize=figsize, dpi=dpi)
    
    # 归一化特征值
    if features is not None:
        vmin, vmax = features.min(), features.max()
        if vmax - vmin < 1e-8:
            vmax = vmin + 1
        norm = Normalize(vmin=vmin, vmax=vmax)
        scalar_map = cm.ScalarMappable(norm=norm, cmap=cmap)
        face_colors = _compute_face_colors(vertices, faces, features, scalar_map)
    else:
        face_colors = np.array([[0.8, 0.8, 0.9, alpha]] * len(faces))
    
    for i, view_name in enumerate(views):
        ax = fig.add_subplot(1, n_views, i + 1, projection='3d')
        
        view_params = VIEWS.get(view_name, {'elev': 0, 'azim': 0, 'name': view_name})
        ax.view_init(elev=view_params['elev'], azim=view_params['azim'])
        
        # 创建3D多边形集合
        mesh = _create_mesh_collection(vertices, faces, face_colors, alpha)
        ax.add_collection3d(mesh)
        
        # 设置坐标轴范围
        _set_axes_equal(ax, vertices)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f"{view_params['name']}\n顶点数: {len(vertices)}", fontsize=10)
        
        # 隐藏坐标轴刻度（更清洁的展示）
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
    
    # 添加colorbar
    if show_colorbar and features is not None:
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(scalar_map, cax=cbar_ax)
        cbar.set_label(feature_name, fontsize=10)
    
    # 添加主标题
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    
    # 添加注释
    if annotations:
        annotation_text = '\n'.join([f"{k}: {v}" for k, v in annotations.items()])
        fig.text(0.02, 0.02, annotation_text, fontsize=8, 
                verticalalignment='bottom', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        fig.savefig(savepath, dpi=dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"图像已保存: {savepath}")
    
    return fig


def render_masked(
    vertices: np.ndarray,
    faces: np.ndarray,
    mask_indices: np.ndarray,
    title: str = "Mask 可视化",
    savepath: str = None,
    views: List[str] = ['lateral_left', 'top', 'front'],
    mask_color: Tuple = (1, 0, 0, 0.8),  # 红色
    normal_color: Tuple = (0.8, 0.8, 0.9, 0.5),  # 浅灰
    figsize: Tuple[int, int] = (15, 5),
    dpi: int = 150,
    mask_ratio: float = None,
    annotations: Dict = None
) -> plt.Figure:
    """
    渲染带mask的网格，高亮显示被mask的顶点
    
    Args:
        vertices: (V, 3) 顶点坐标
        faces: (F, 3) 面索引
        mask_indices: 被mask的顶点索引
        title: 图像标题
        savepath: 保存路径
        views: 视角列表
        mask_color: mask顶点颜色 (R, G, B, A)
        normal_color: 正常顶点颜色
        figsize: 图像大小
        dpi: 分辨率
        mask_ratio: mask比例（用于注释）
        annotations: 额外注释
        
    Returns:
        matplotlib Figure对象
    """
    n_views = len(views)
    fig = plt.figure(figsize=figsize, dpi=dpi)
    
    # 创建顶点mask布尔数组
    n_vertices = vertices.shape[0]
    mask = np.zeros(n_vertices, dtype=bool)
    mask[mask_indices] = True
    
    # 计算面颜色（如果面的任一顶点被mask，则高亮该面）
    face_mask = mask[faces].any(axis=1)
    face_colors = np.array([mask_color if m else normal_color for m in face_mask])
    
    for i, view_name in enumerate(views):
        ax = fig.add_subplot(1, n_views, i + 1, projection='3d')
        
        view_params = VIEWS.get(view_name, {'elev': 0, 'azim': 0, 'name': view_name})
        ax.view_init(elev=view_params['elev'], azim=view_params['azim'])
        
        # 创建网格
        mesh = _create_mesh_collection(vertices, faces, face_colors, alpha=1.0)
        ax.add_collection3d(mesh)
        
        _set_axes_equal(ax, vertices)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f"{view_params['name']}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=mask_color[:3], alpha=mask_color[3], label=f'被Mask顶点 ({len(mask_indices)})'),
        Patch(facecolor=normal_color[:3], alpha=normal_color[3], label=f'正常顶点 ({n_vertices - len(mask_indices)})')
    ]
    fig.legend(handles=legend_elements, loc='upper right', fontsize=9)
    
    # 标题
    mask_pct = mask_ratio * 100 if mask_ratio else len(mask_indices) / n_vertices * 100
    fig.suptitle(f"{title}\nMask比例: {mask_pct:.1f}%", fontsize=14, fontweight='bold', y=1.02)
    
    # 注释
    if annotations:
        annotation_text = '\n'.join([f"{k}: {v}" for k, v in annotations.items()])
        fig.text(0.02, 0.02, annotation_text, fontsize=8,
                verticalalignment='bottom', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        fig.savefig(savepath, dpi=dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"图像已保存: {savepath}")
    
    return fig


def render_clusters(
    vertices: np.ndarray,
    faces: np.ndarray,
    cluster_labels: np.ndarray,
    title: str = "聚类可视化",
    savepath: str = None,
    views: List[str] = ['lateral_left', 'top'],
    figsize: Tuple[int, int] = (12, 5),
    dpi: int = 150,
    n_colors: int = 20,
    annotations: Dict = None
) -> plt.Figure:
    """
    渲染cluster分布（用于展示池化映射）
    
    Args:
        vertices: (V, 3) 顶点坐标
        faces: (F, 3) 面索引
        cluster_labels: (V,) 每个顶点的cluster标签
        title: 图像标题
        savepath: 保存路径
        views: 视角列表
        figsize: 图像大小
        dpi: 分辨率
        n_colors: 颜色数量（会循环使用）
        annotations: 额外注释
        
    Returns:
        matplotlib Figure对象
    """
    n_views = len(views)
    fig = plt.figure(figsize=figsize, dpi=dpi)
    
    # 创建离散颜色映射
    n_clusters = len(np.unique(cluster_labels))
    colors = plt.cm.tab20(np.linspace(0, 1, min(n_colors, n_clusters)))
    
    # 映射cluster到颜色
    cluster_colors = colors[cluster_labels % n_colors]
    
    # 计算面颜色（使用第一个顶点的颜色）
    face_colors = cluster_colors[faces[:, 0]]
    
    for i, view_name in enumerate(views):
        ax = fig.add_subplot(1, n_views, i + 1, projection='3d')
        
        view_params = VIEWS.get(view_name, {'elev': 0, 'azim': 0, 'name': view_name})
        ax.view_init(elev=view_params['elev'], azim=view_params['azim'])
        
        mesh = _create_mesh_collection(vertices, faces, face_colors, alpha=0.9)
        ax.add_collection3d(mesh)
        
        _set_axes_equal(ax, vertices)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f"{view_params['name']}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
    
    # 标题和注释
    fig.suptitle(f"{title}\n聚类数: {n_clusters}", fontsize=14, fontweight='bold', y=1.02)
    
    if annotations:
        annotation_text = '\n'.join([f"{k}: {v}" for k, v in annotations.items()])
        fig.text(0.02, 0.02, annotation_text, fontsize=8,
                verticalalignment='bottom', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        fig.savefig(savepath, dpi=dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"图像已保存: {savepath}")
    
    return fig


def render_difference_heatmap(
    vertices: np.ndarray,
    faces: np.ndarray,
    input_features: np.ndarray,
    output_features: np.ndarray,
    title: str = "重建误差热力图",
    savepath: str = None,
    views: List[str] = ['lateral_left', 'lateral_right', 'top'],
    cmap: str = 'hot',
    figsize: Tuple[int, int] = (15, 5),
    dpi: int = 150,
    feature_idx: int = 0,
    annotations: Dict = None
) -> plt.Figure:
    """
    渲染输入输出差异热力图
    
    Args:
        vertices: (V, 3) 顶点坐标
        faces: (F, 3) 面索引
        input_features: (C, V) 或 (V,) 输入特征
        output_features: (C, V) 或 (V,) 输出特征
        title: 图像标题
        savepath: 保存路径
        views: 视角列表
        cmap: 颜色映射
        figsize: 图像大小
        dpi: 分辨率
        feature_idx: 使用哪个特征通道
        annotations: 额外注释
        
    Returns:
        matplotlib Figure对象
    """
    # 计算差异
    if len(input_features.shape) == 2:
        input_feat = input_features[feature_idx]
        output_feat = output_features[feature_idx]
    else:
        input_feat = input_features
        output_feat = output_features
    
    diff = np.abs(input_feat - output_feat)
    
    # 计算统计信息
    mae = diff.mean()
    max_err = diff.max()
    
    n_views = len(views)
    fig = plt.figure(figsize=figsize, dpi=dpi)
    
    # 归一化
    vmin, vmax = 0, diff.max()
    if vmax < 1e-8:
        vmax = 1
    norm = Normalize(vmin=vmin, vmax=vmax)
    scalar_map = cm.ScalarMappable(norm=norm, cmap=cmap)
    face_colors = _compute_face_colors(vertices, faces, diff, scalar_map)
    
    for i, view_name in enumerate(views):
        ax = fig.add_subplot(1, n_views, i + 1, projection='3d')
        
        view_params = VIEWS.get(view_name, {'elev': 0, 'azim': 0, 'name': view_name})
        ax.view_init(elev=view_params['elev'], azim=view_params['azim'])
        
        mesh = _create_mesh_collection(vertices, faces, face_colors, alpha=1.0)
        ax.add_collection3d(mesh)
        
        _set_axes_equal(ax, vertices)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f"{view_params['name']}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
    
    # Colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(scalar_map, cax=cbar_ax)
    cbar.set_label('绝对误差', fontsize=10)
    
    # 标题
    fig.suptitle(f"{title}\n平均绝对误差(MAE): {mae:.4f} | 最大误差: {max_err:.4f}",
                fontsize=14, fontweight='bold', y=1.02)
    
    if annotations:
        annotation_text = '\n'.join([f"{k}: {v}" for k, v in annotations.items()])
        fig.text(0.02, 0.02, annotation_text, fontsize=8,
                verticalalignment='bottom', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        fig.savefig(savepath, dpi=dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"图像已保存: {savepath}")
    
    return fig


def render_tensor_shape(
    shape: Tuple,
    name: str,
    savepath: str = None,
    figsize: Tuple[int, int] = (4, 2),
    dpi: int = 100
) -> plt.Figure:
    """
    渲染张量形状示意图
    
    Args:
        shape: 张量形状
        name: 张量名称
        savepath: 保存路径
        figsize: 图像大小
        dpi: 分辨率
        
    Returns:
        matplotlib Figure对象
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # 绘制形状框
    if len(shape) == 2:
        text = f"形状: [{shape[0]}, {shape[1]}]\nV={shape[0]}, C={shape[1]}"
    elif len(shape) == 3:
        text = f"形状: [{shape[0]}, {shape[1]}, {shape[2]}]\nB={shape[0]}, V={shape[1]}, C={shape[2]}"
    else:
        text = f"形状: {shape}"
    
    ax.text(0.5, 0.5, f"{name}\n{text}", fontsize=12,
           ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        fig.savefig(savepath, dpi=dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
    
    return fig


def render_phenotype_vector(
    phenotype: Dict,
    savepath: str = None,
    figsize: Tuple[int, int] = (6, 4),
    dpi: int = 100
) -> plt.Figure:
    """
    渲染表型向量可视化
    
    Args:
        phenotype: 表型字典
        savepath: 保存路径
        figsize: 图像大小
        dpi: 分辨率
        
    Returns:
        matplotlib Figure对象
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    keys = list(phenotype.keys())
    values = [phenotype[k] for k in keys]
    
    # 中文标签
    labels = []
    for k in keys:
        if k == 'age':
            labels.append('年龄')
        elif k == 'sex':
            labels.append('性别')
        else:
            labels.append(k)
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(keys)))
    bars = ax.barh(labels, values, color=colors)
    
    # 添加数值标签
    for bar, val, key in zip(bars, values, keys):
        if key == 'sex':
            label = '男' if val == 1 else '女'
        else:
            label = f'{val:.1f}'
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
               label, va='center', fontsize=10)
    
    ax.set_xlabel('数值')
    ax.set_title('表型信息 (V_C)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        fig.savefig(savepath, dpi=dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"图像已保存: {savepath}")
    
    return fig


def render_mask_token(
    mask_token: np.ndarray,
    savepath: str = None,
    figsize: Tuple[int, int] = (8, 2),
    dpi: int = 100
) -> plt.Figure:
    """
    渲染mask token向量
    
    Args:
        mask_token: (C,) mask token向量
        savepath: 保存路径
        figsize: 图像大小
        dpi: 分辨率
        
    Returns:
        matplotlib Figure对象
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    C = len(mask_token)
    
    # 绘制热力图形式的向量
    ax.imshow(mask_token.reshape(1, -1), cmap='coolwarm', aspect='auto')
    
    ax.set_xlabel(f'通道 (C={C})')
    ax.set_ylabel('')
    ax.set_yticks([])
    ax.set_title('Mask Token (可学习参数)', fontsize=12, fontweight='bold')
    
    # 添加colorbar
    cbar = plt.colorbar(ax.images[0], ax=ax, orientation='vertical', shrink=0.8)
    cbar.set_label('数值')
    
    plt.tight_layout()
    
    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        fig.savefig(savepath, dpi=dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        print(f"图像已保存: {savepath}")
    
    return fig


# ============== 辅助函数 ==============

def _compute_face_colors(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_values: np.ndarray,
    scalar_map
) -> np.ndarray:
    """计算每个面的颜色（取顶点平均值）"""
    face_values = vertex_values[faces].mean(axis=1)
    colors = scalar_map.to_rgba(face_values)
    return colors


def _create_mesh_collection(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_colors: np.ndarray,
    alpha: float = 1.0
) -> Poly3DCollection:
    """创建3D多边形集合"""
    # 获取面的顶点坐标
    triangles = vertices[faces]
    
    mesh = Poly3DCollection(triangles, alpha=alpha)
    mesh.set_facecolor(face_colors)
    mesh.set_edgecolor('none')  # 不显示边
    
    return mesh


def _set_axes_equal(ax, vertices: np.ndarray):
    """设置坐标轴等比例"""
    max_range = np.array([
        vertices[:, 0].max() - vertices[:, 0].min(),
        vertices[:, 1].max() - vertices[:, 1].min(),
        vertices[:, 2].max() - vertices[:, 2].min()
    ]).max() / 2.0
    
    mid_x = (vertices[:, 0].max() + vertices[:, 0].min()) * 0.5
    mid_y = (vertices[:, 1].max() + vertices[:, 1].min()) * 0.5
    mid_z = (vertices[:, 2].max() + vertices[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)


def close_all_figures():
    """关闭所有matplotlib图形"""
    plt.close('all')
