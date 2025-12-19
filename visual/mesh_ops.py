

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans


def decimate_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_vertices: int,
    method: str = 'kmeans'
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    下采样网格到目标顶点数
    
    Args:
        vertices: (V, 3) 原始顶点坐标
        faces: (F, 3) 原始面索引
        target_vertices: 目标顶点数
        method: 下采样方法 ('kmeans', 'uniform')
        
    Returns:
        new_vertices: (target_vertices, 3) 下采样后顶点
        new_faces: (F', 3) 下采样后面索引
        mapping: (V,) 原顶点到新顶点的映射
    """
    n_vertices = vertices.shape[0]
    
    if target_vertices >= n_vertices:
        return vertices.copy(), faces.copy(), np.arange(n_vertices)
    
    if method == 'kmeans':
        return _decimate_kmeans(vertices, faces, target_vertices)
    elif method == 'uniform':
        return _decimate_uniform(vertices, faces, target_vertices)
    else:
        raise ValueError(f"未知的下采样方法: {method}")


def _decimate_kmeans(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_vertices: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """使用KMeans聚类进行下采样"""
    
    # KMeans聚类
    kmeans = MiniBatchKMeans(
        n_clusters=target_vertices,
        random_state=42,
        batch_size=min(10000, vertices.shape[0]),
        max_iter=100,
        n_init=3
    )
    cluster_labels = kmeans.fit_predict(vertices)
    new_vertices = kmeans.cluster_centers_.astype(np.float32)
    mapping = cluster_labels.astype(np.int32)
    
    # 重建faces
    new_faces = _rebuild_faces(faces, mapping, target_vertices)
    
    return new_vertices, new_faces, mapping


def _decimate_uniform(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_vertices: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """均匀下采样"""
    
    n_vertices = vertices.shape[0]
    
    # 均匀选择顶点
    step = n_vertices / target_vertices
    selected_indices = np.array([int(i * step) for i in range(target_vertices)])
    
    new_vertices = vertices[selected_indices].copy()
    
    # 构建KD树找最近邻
    tree = cKDTree(new_vertices)
    _, mapping = tree.query(vertices, k=1)
    mapping = mapping.astype(np.int32)
    
    # 重建faces
    new_faces = _rebuild_faces(faces, mapping, target_vertices)
    
    return new_vertices, new_faces, mapping


def _rebuild_faces(
    faces: np.ndarray,
    mapping: np.ndarray,
    n_new_vertices: int
) -> np.ndarray:
    """根据顶点映射重建面"""
    
    # 映射面顶点
    new_face_vertices = mapping[faces]
    
    # 移除退化面（三个顶点相同或两个顶点相同）
    valid_mask = (
        (new_face_vertices[:, 0] != new_face_vertices[:, 1]) &
        (new_face_vertices[:, 1] != new_face_vertices[:, 2]) &
        (new_face_vertices[:, 0] != new_face_vertices[:, 2])
    )
    
    new_faces = new_face_vertices[valid_mask]
    
    # 去重
    new_faces = np.sort(new_faces, axis=1)
    new_faces = np.unique(new_faces, axis=0)
    
    return new_faces.astype(np.int32)


def build_pool_mapping(
    vertices: np.ndarray,
    faces: np.ndarray,
    levels: List[int]
) -> List[Dict[str, np.ndarray]]:
    """
    构建多级池化映射
    
    Args:
        vertices: (V, 3) 顶点坐标
        faces: (F, 3) 面索引
        levels: 各级目标顶点数列表，如 [20481, 10240, 5120, 2560]
        
    Returns:
        list of dicts, 每个dict包含:
        - pool_indices: (n_clusters, max_pool_size) 每个cluster包含的原顶点
        - pool_weights: (n_clusters, max_pool_size) 池化权重
        - unpool_indices: (n_source,) 每个原顶点对应的cluster
        - cluster_centers: (n_clusters, 3) 聚类中心
        - n_source: 源顶点数
        - n_target: 目标顶点数
    """
    mappings = []
    current_vertices = vertices.copy()
    current_faces = faces.copy()
    
    for target_n in levels:
        mapping_dict = _build_single_level_mapping(
            current_vertices, current_faces, target_n
        )
        mappings.append(mapping_dict)
        
        # 更新当前顶点为下采样后的顶点
        current_vertices = mapping_dict['cluster_centers']
        # 重建faces
        current_faces = _rebuild_faces(
            current_faces, mapping_dict['unpool_indices'], target_n
        )
    
    return mappings


def _build_single_level_mapping(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_clusters: int
) -> Dict[str, np.ndarray]:
    """构建单级池化映射"""
    
    n_source = vertices.shape[0]
    
    # KMeans聚类
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=42,
        batch_size=min(10000, n_source),
        max_iter=100,
        n_init=3
    )
    cluster_labels = kmeans.fit_predict(vertices)
    cluster_centers = kmeans.cluster_centers_.astype(np.float32)
    
    # 构建pool_indices和pool_weights
    pool_map = {}
    for idx, label in enumerate(cluster_labels):
        if label not in pool_map:
            pool_map[label] = []
        pool_map[label].append(idx)
    
    max_pool_size = max(len(v) for v in pool_map.values())
    pool_indices = np.full((n_clusters, max_pool_size), -1, dtype=np.int32)
    pool_weights = np.zeros((n_clusters, max_pool_size), dtype=np.float32)
    
    for cluster_id, vertex_indices in pool_map.items():
        n_verts = len(vertex_indices)
        pool_indices[cluster_id, :n_verts] = vertex_indices
        pool_weights[cluster_id, :n_verts] = 1.0 / n_verts
    
    unpool_indices = cluster_labels.astype(np.int32)
    
    return {
        'pool_indices': pool_indices,
        'pool_weights': pool_weights,
        'unpool_indices': unpool_indices,
        'cluster_centers': cluster_centers,
        'n_source': n_source,
        'n_target': n_clusters
    }


def build_incidence_matrix(
    n_vertices: int,
    faces: np.ndarray
) -> 'csr_matrix':
    """
    构建顶点-面关联稀疏矩阵
    
    Args:
        n_vertices: 顶点数
        faces: (F, 3) 面索引
        
    Returns:
        M: (V, F) 稀疏关联矩阵
    """
    from scipy.sparse import csr_matrix, lil_matrix
    
    n_faces = faces.shape[0]
    M = lil_matrix((n_vertices, n_faces), dtype=np.float32)
    
    for f_idx, face in enumerate(faces):
        for v_idx in face:
            M[v_idx, f_idx] = 1.0
    
    return csr_matrix(M)


def compute_face_normals(
    vertices: np.ndarray,
    faces: np.ndarray
) -> np.ndarray:
    """
    计算面法向量
    
    Args:
        vertices: (V, 3) 顶点坐标
        faces: (F, 3) 面索引
        
    Returns:
        normals: (F, 3) 面法向量（已归一化）
    """
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    
    edge1 = v1 - v0
    edge2 = v2 - v0
    
    normals = np.cross(edge1, edge2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    normals = normals / norms
    
    return normals.astype(np.float32)


def compute_face_angles(
    vertices: np.ndarray,
    faces: np.ndarray
) -> np.ndarray:
    """
    计算面法向量的球坐标角度 (theta, phi)
    用于球谐函数卷积
    
    Args:
        vertices: (V, 3) 顶点坐标
        faces: (F, 3) 面索引
        
    Returns:
        angles: (F, 2) 每个面的 (theta, phi)
    """
    normals = compute_face_normals(vertices, faces)
    
    # 转换为球坐标
    x, y, z = normals[:, 0], normals[:, 1], normals[:, 2]
    
    # theta: 极角 [0, pi]
    theta = np.arccos(np.clip(z, -1, 1))
    
    # phi: 方位角 [0, 2*pi]
    phi = np.arctan2(y, x)
    phi = np.where(phi < 0, phi + 2 * np.pi, phi)
    
    angles = np.stack([theta, phi], axis=1).astype(np.float32)
    return angles


def compute_vertex_to_faces(
    n_vertices: int,
    faces: np.ndarray,
    max_adj_faces: int = 8
) -> np.ndarray:
    """
    计算每个顶点的邻接面索引
    
    Args:
        n_vertices: 顶点数
        faces: (F, 3) 面索引
        max_adj_faces: 最大邻接面数
        
    Returns:
        vertex_to_faces: (V, max_adj_faces) 每个顶点的邻接面索引，-1表示无效
    """
    # 构建邻接列表
    adj_faces = [[] for _ in range(n_vertices)]
    
    for f_idx, face in enumerate(faces):
        for v_idx in face:
            if len(adj_faces[v_idx]) < max_adj_faces:
                adj_faces[v_idx].append(f_idx)
    
    # 转换为数组
    vertex_to_faces = np.full((n_vertices, max_adj_faces), -1, dtype=np.int32)
    for v_idx, f_list in enumerate(adj_faces):
        vertex_to_faces[v_idx, :len(f_list)] = f_list
    
    return vertex_to_faces


def get_pool_level_info(pooling_data: Dict[str, np.ndarray]) -> List[Dict]:
    """
    从池化数据中提取各级信息
    
    Args:
        pooling_data: 池化映射数据
        
    Returns:
        各级信息列表
    """
    levels = []
    level_idx = 0
    
    while f'pool_indices_{level_idx}' in pooling_data:
        pool_indices = pooling_data[f'pool_indices_{level_idx}']
        unpool_indices = pooling_data[f'unpool_indices_{level_idx}']
        
        # 统计每个cluster的顶点数
        valid_counts = (pool_indices >= 0).sum(axis=1)
        
        info = {
            '层级': level_idx,
            '源顶点数': unpool_indices.shape[0],
            '目标顶点数': pool_indices.shape[0],
            '下采样率': unpool_indices.shape[0] / pool_indices.shape[0],
            '每cluster最小顶点': int(valid_counts.min()),
            '每cluster最大顶点': int(valid_counts.max()),
            '每cluster平均顶点': float(valid_counts.mean()),
        }
        levels.append(info)
        level_idx += 1
    
    return levels


def visualize_cluster_distribution(
    pooling_data: Dict[str, np.ndarray],
    level: int = 0
) -> Dict[str, np.ndarray]:
    """
    获取用于可视化的cluster分布数据
    
    Args:
        pooling_data: 池化映射数据
        level: 池化层级
        
    Returns:
        包含可视化所需数据的字典
    """
    pool_indices = pooling_data[f'pool_indices_{level}']
    unpool_indices = pooling_data[f'unpool_indices_{level}']
    
    # 每个cluster的顶点数
    valid_counts = (pool_indices >= 0).sum(axis=1)
    
    # 为每个原顶点分配cluster颜色
    n_clusters = pool_indices.shape[0]
    cluster_colors = np.zeros(unpool_indices.shape[0], dtype=np.int32)
    cluster_colors = unpool_indices  # 直接使用cluster ID作为颜色
    
    return {
        'cluster_labels': cluster_colors,
        'cluster_sizes': valid_counts,
        'n_clusters': n_clusters
    }
