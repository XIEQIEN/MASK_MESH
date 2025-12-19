

import os
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import pandas as pd


def load_sample_data(
    npz_path: str,
    pooling_maps_path: str = None,
    phenotype_csv: str = None,
    subject_id: str = None
) -> Dict[str, Any]:
    """
    加载单个样本的完整数据
    
    Args:
        npz_path: .npz文件路径
        pooling_maps_path: 池化映射文件路径
        phenotype_csv: 表型信息CSV（可选）
        subject_id: 受试者ID（用于查询表型）
        
    Returns:
        包含以下键的字典：
        - vertices: (V, 3) 顶点坐标
        - faces: (F, 3) 面索引
        - features: (C, V) 每顶点特征
        - roi_labels: (V,) ROI标签
        - phenotype: dict 表型信息
        - pooling_data: dict 池化映射（如果提供）
    """
    data = np.load(npz_path)
    result = {}
    
    # 加载基本数据
    if 'vertices' in data.files:
        result['vertices'] = data['vertices'].astype(np.float32)
    elif 'verts' in data.files:
        result['vertices'] = data['verts'].astype(np.float32)
    else:
        # 如果没有顶点坐标，尝试从其他来源推断
        # 对于40962顶点的标准网格，使用球面坐标
        n_vertices = data['features'].shape[1] if 'features' in data.files else 40962
        result['vertices'] = _generate_icosphere_vertices(n_vertices)
    
    if 'faces' in data.files:
        result['faces'] = data['faces'].astype(np.int32)
    else:
        # 生成标准icosphere的面索引
        n_vertices = result['vertices'].shape[0]
        result['faces'] = _generate_icosphere_faces(n_vertices)
    
    # 加载特征
    if 'features' in data.files:
        result['features'] = data['features'].astype(np.float32)
    
    # 加载ROI标签
    if 'roi_labels' in data.files:
        result['roi_labels'] = data['roi_labels'].astype(np.int32)
    elif 'roi' in data.files:
        result['roi_labels'] = data['roi'].astype(np.int32)
    
    # 尝试从不同位置加载面索引信息
    for key in data.files:
        if key not in result:
            result[key] = data[key]
    
    # 加载表型信息
    result['phenotype'] = {}
    if phenotype_csv and subject_id and os.path.exists(phenotype_csv):
        try:
            df = pd.read_csv(phenotype_csv)
            row = df[df['subject_id'] == subject_id]
            if len(row) > 0:
                result['phenotype']['age'] = float(row['age'].values[0])
                result['phenotype']['sex'] = float(row['sex'].values[0])
        except Exception as e:
            print(f"警告: 无法加载表型信息 - {e}")
    
    # 加载池化映射
    if pooling_maps_path and os.path.exists(pooling_maps_path):
        pooling_data = np.load(pooling_maps_path)
        result['pooling_data'] = {key: pooling_data[key] for key in pooling_data.files}
    
    return result


def _generate_icosphere_vertices(n_vertices: int) -> np.ndarray:
    """
    生成标准icosphere顶点坐标
    对于HCP数据，使用标准32k球面网格
    """
    # 使用Fibonacci球面分布近似
    indices = np.arange(n_vertices, dtype=np.float32)
    phi = np.pi * (3.0 - np.sqrt(5.0))  # 黄金角
    
    y = 1 - (indices / (n_vertices - 1)) * 2  # y goes from 1 to -1
    radius = np.sqrt(1 - y * y)
    theta = phi * indices
    
    x = np.cos(theta) * radius
    z = np.sin(theta) * radius
    
    vertices = np.stack([x, y, z], axis=1).astype(np.float32)
    return vertices * 100  # 缩放到合理大小


def _generate_icosphere_faces(n_vertices: int) -> np.ndarray:
    """
    生成球面网格的面索引
    使用Delaunay三角化或最近邻构建
    """
    from scipy.spatial import ConvexHull
    
    # 对于球面顶点，使用凸包
    vertices = _generate_icosphere_vertices(n_vertices)
    
    try:
        hull = ConvexHull(vertices)
        faces = hull.simplices.astype(np.int32)
    except Exception:
        # 如果凸包失败，使用简单的三角化
        n_faces = n_vertices * 2 - 4  # 欧拉公式近似
        faces = np.zeros((n_faces, 3), dtype=np.int32)
        for i in range(n_faces):
            faces[i] = [i % n_vertices, (i + 1) % n_vertices, (i + 2) % n_vertices]
    
    return faces


def cache_sample(
    input_path: str,
    output_path: str,
    pooling_maps_path: str = None,
    phenotype_csv: str = None,
    subject_id: str = None
) -> None:
    """
    缓存单样本数据为统一格式的.npz文件
    
    Args:
        input_path: 输入文件路径
        output_path: 输出.npz路径
        pooling_maps_path: 池化映射路径
        phenotype_csv: 表型CSV路径
        subject_id: 受试者ID
    """
    data = load_sample_data(
        input_path,
        pooling_maps_path=pooling_maps_path,
        phenotype_csv=phenotype_csv,
        subject_id=subject_id
    )
    
    # 计算邻接信息
    if 'faces' in data:
        adj_indices, adj_counts = build_adjacency(
            data['vertices'], data['faces']
        )
        data['adj_indices'] = adj_indices
        data['adj_counts'] = adj_counts
    
    # 保存为单个npz文件
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    save_dict = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            save_dict[key] = value
        elif isinstance(value, dict):
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, np.ndarray):
                    save_dict[f"{key}_{sub_key}"] = sub_value
                elif isinstance(sub_value, (int, float)):
                    save_dict[f"{key}_{sub_key}"] = np.array([sub_value])
    
    np.savez_compressed(output_path, **save_dict)
    print(f"已缓存数据到: {output_path}")


def build_adjacency(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_neighbors: int = 8
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从faces构建顶点邻接关系
    
    Args:
        vertices: (V, 3) 顶点坐标
        faces: (F, 3) 面索引
        max_neighbors: 最大邻居数
        
    Returns:
        adj_indices: (V, max_neighbors) 邻居索引，-1表示无效
        adj_counts: (V,) 每个顶点的邻居数
    """
    n_vertices = vertices.shape[0]
    
    # 构建邻接列表
    adj_list = [set() for _ in range(n_vertices)]
    
    for face in faces:
        v0, v1, v2 = face
        adj_list[v0].add(v1)
        adj_list[v0].add(v2)
        adj_list[v1].add(v0)
        adj_list[v1].add(v2)
        adj_list[v2].add(v0)
        adj_list[v2].add(v1)
    
    # 转换为固定大小数组
    adj_indices = np.full((n_vertices, max_neighbors), -1, dtype=np.int32)
    adj_counts = np.zeros(n_vertices, dtype=np.int32)
    
    for i, neighbors in enumerate(adj_list):
        neighbors = list(neighbors)[:max_neighbors]
        adj_counts[i] = len(neighbors)
        adj_indices[i, :len(neighbors)] = neighbors
    
    return adj_indices, adj_counts


def get_feature_names(n_features: int = 4) -> list:
    """
    获取特征名称列表
    
    默认HCP特征:
    - thickness: 皮层厚度
    - sulc: 脑沟深度
    - myelin: 髓鞘含量
    - curvature: 曲率
    """
    default_names = ['皮层厚度', '脑沟深度', '髓鞘含量', '曲率']
    if n_features <= len(default_names):
        return default_names[:n_features]
    else:
        return default_names + [f'特征{i+1}' for i in range(len(default_names), n_features)]


def summarize_sample(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    生成样本摘要信息
    
    Args:
        data: load_sample_data返回的数据字典
        
    Returns:
        摘要信息字典
    """
    summary = {
        '顶点数': data['vertices'].shape[0] if 'vertices' in data else 'N/A',
        '面数': data['faces'].shape[0] if 'faces' in data else 'N/A',
        '特征数': data['features'].shape[0] if 'features' in data else 'N/A',
    }
    
    if 'features' in data:
        features = data['features']
        feature_names = get_feature_names(features.shape[0])
        for i, name in enumerate(feature_names):
            summary[f'{name}_范围'] = f"[{features[i].min():.3f}, {features[i].max():.3f}]"
            summary[f'{name}_均值'] = f"{features[i].mean():.3f}"
    
    if 'roi_labels' in data:
        n_rois = len(np.unique(data['roi_labels']))
        summary['ROI数量'] = n_rois
    
    if 'phenotype' in data:
        for key, value in data['phenotype'].items():
            if key == 'age':
                summary['年龄'] = f"{value:.1f}"
            elif key == 'sex':
                summary['性别'] = '男' if value == 1 else '女'
    
    return summary
