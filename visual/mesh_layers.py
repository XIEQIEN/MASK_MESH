"""
================================================================================
mesh_layers.py - 模型层前向推理模块
================================================================================
功能说明：
1. Vertex2VertexConv - 球谐卷积前向
2. Pool/Unpool - 池化/反池化操作
3. Mask - 顶点遮蔽操作
4. Phenotype嵌入

这是纯推理版本，用于可视化，不包含训练相关代码。

依赖库：numpy, torch(可选)
================================================================================
"""

import numpy as np
from typing import Dict, Tuple, Optional, Union, Any

# 可选导入torch
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None


def _is_tensor(x) -> bool:
    """检查是否为torch张量"""
    return HAS_TORCH and torch is not None and isinstance(x, torch.Tensor)


def vertex2vertex_conv(
    H: Union[np.ndarray, Any],
    adj_indices: np.ndarray,
    adj_counts: np.ndarray = None,
    weights: np.ndarray = None,
    mode: str = 'mean'
) -> Union[np.ndarray, Any]:
    """
    顶点到顶点卷积（简化版，用于可视化）
    
    实现邻域聚合：h_v' = W_self * h_v + W_neighbor * mean(h_neighbors)
    
    Args:
        H: (B, V, C) 或 (V, C) 输入特征
        adj_indices: (V, max_neighbors) 邻接索引，-1表示无效
        adj_counts: (V,) 每个顶点的邻居数（可选）
        weights: 卷积权重（可选）
        mode: 聚合模式 ('mean', 'max', 'sum')
        
    Returns:
        H_out: 与输入相同形状的输出特征
    """
    is_tensor = _is_tensor(H)
    is_batched = len(H.shape) == 3
    
    if is_tensor:
        H_np = H.detach().cpu().numpy()
    else:
        H_np = H
    
    if not is_batched:
        H_np = H_np[np.newaxis, ...]  # (1, V, C)
    
    B, V, C = H_np.shape
    H_out = np.zeros_like(H_np)
    
    # 构建有效邻居掩码
    valid_mask = adj_indices >= 0
    adj_clamped = np.clip(adj_indices, 0, V - 1)
    
    for b in range(B):
        for v in range(V):
            # 自身特征
            h_self = H_np[b, v, :]
            
            # 邻居特征聚合
            n_neighbors = valid_mask[v].sum()
            if n_neighbors > 0:
                neighbor_indices = adj_clamped[v, valid_mask[v]]
                neighbor_feats = H_np[b, neighbor_indices, :]
                
                if mode == 'mean':
                    h_neighbor = neighbor_feats.mean(axis=0)
                elif mode == 'max':
                    h_neighbor = neighbor_feats.max(axis=0)
                elif mode == 'sum':
                    h_neighbor = neighbor_feats.sum(axis=0)
                else:
                    h_neighbor = neighbor_feats.mean(axis=0)
            else:
                h_neighbor = np.zeros(C)
            
            # 简单线性组合
            H_out[b, v, :] = 0.5 * h_self + 0.5 * h_neighbor
    
    if not is_batched:
        H_out = H_out[0]
    
    if is_tensor:
        return torch.from_numpy(H_out).to(H.device)
    return H_out


def pool(
    H: Union[np.ndarray, Any],
    pool_indices: np.ndarray,
    pool_weights: np.ndarray = None,
    mode: str = 'max'
) -> Union[np.ndarray, Any]:
    """
    网格池化操作
    
    论文公式(8): h_C = max_{v∈C} h_v
    
    Args:
        H: (B, V, C) 或 (V, C) 输入特征
        pool_indices: (n_clusters, max_pool_size) 每个cluster的顶点索引
        pool_weights: (n_clusters, max_pool_size) 池化权重（可选）
        mode: 池化模式 ('max', 'mean', 'weighted')
        
    Returns:
        H_pooled: (B, n_clusters, C) 池化后特征
    """
    is_tensor = _is_tensor(H)
    is_batched = len(H.shape) == 3
    
    if is_tensor:
        H_np = H.detach().cpu().numpy()
    else:
        H_np = H
    
    if not is_batched:
        H_np = H_np[np.newaxis, ...]
    
    B, V, C = H_np.shape
    n_clusters = pool_indices.shape[0]
    
    H_pooled = np.zeros((B, n_clusters, C), dtype=H_np.dtype)
    
    valid_mask = pool_indices >= 0
    indices_clamped = np.clip(pool_indices, 0, V - 1)
    
    for b in range(B):
        for c in range(n_clusters):
            valid = valid_mask[c]
            if valid.sum() == 0:
                continue
            
            cluster_indices = indices_clamped[c, valid]
            cluster_feats = H_np[b, cluster_indices, :]  # (k, C)
            
            if mode == 'max':
                H_pooled[b, c, :] = cluster_feats.max(axis=0)
            elif mode == 'mean':
                H_pooled[b, c, :] = cluster_feats.mean(axis=0)
            elif mode == 'weighted' and pool_weights is not None:
                weights = pool_weights[c, valid]
                weights = weights / (weights.sum() + 1e-8)
                H_pooled[b, c, :] = (cluster_feats * weights[:, np.newaxis]).sum(axis=0)
            else:
                H_pooled[b, c, :] = cluster_feats.max(axis=0)
    
    if not is_batched:
        H_pooled = H_pooled[0]
    
    if is_tensor:
        return torch.from_numpy(H_pooled).to(H.device)
    return H_pooled


def unpool(
    H_pooled: Union[np.ndarray, Any],
    unpool_indices: np.ndarray
) -> Union[np.ndarray, Any]:
    """
    网格反池化操作
    
    将cluster特征广播回原始顶点
    
    Args:
        H_pooled: (B, n_clusters, C) 或 (n_clusters, C) 池化后特征
        unpool_indices: (V,) 每个原顶点对应的cluster索引
        
    Returns:
        H_up: (B, V, C) 反池化后特征
    """
    is_tensor = _is_tensor(H_pooled)
    is_batched = len(H_pooled.shape) == 3
    
    if is_tensor:
        H_np = H_pooled.detach().cpu().numpy()
    else:
        H_np = H_pooled
    
    if not is_batched:
        H_np = H_np[np.newaxis, ...]
    
    B, n_clusters, C = H_np.shape
    V = unpool_indices.shape[0]
    
    H_up = np.zeros((B, V, C), dtype=H_np.dtype)
    
    for b in range(B):
        H_up[b] = H_np[b, unpool_indices, :]
    
    if not is_batched:
        H_up = H_up[0]
    
    if is_tensor:
        return torch.from_numpy(H_up).to(H_pooled.device)
    return H_up


def mask_vertices(
    H: Union[np.ndarray, Any],
    mask_indices: np.ndarray,
    mask_token: Union[np.ndarray, Any] = None
) -> Tuple[Union[np.ndarray, Any], np.ndarray]:
    """
    遮蔽指定顶点
    
    论文公式(1): 将masked顶点替换为可学习的mask token
    
    Args:
        H: (B, V, C) 或 (V, C) 输入特征
        mask_indices: 需要遮蔽的顶点索引
        mask_token: (C,) mask token向量，如果为None则使用0
        
    Returns:
        H_masked: 遮蔽后的特征
        mask: (V,) bool数组，True表示被遮蔽
    """
    is_tensor = _is_tensor(H)
    is_batched = len(H.shape) == 3
    
    if is_tensor:
        H_np = H.detach().cpu().numpy()
        if mask_token is not None and _is_tensor(mask_token):
            mask_token = mask_token.detach().cpu().numpy()
    else:
        H_np = H
    
    if not is_batched:
        H_np = H_np[np.newaxis, ...]
    
    B, V, C = H_np.shape
    H_masked = H_np.copy()
    
    # 创建mask
    mask = np.zeros(V, dtype=bool)
    mask[mask_indices] = True
    
    # 创建mask token
    if mask_token is None:
        mask_token = np.zeros(C, dtype=H_np.dtype)
    
    # 应用mask
    for b in range(B):
        H_masked[b, mask, :] = mask_token
    
    if not is_batched:
        H_masked = H_masked[0]
    
    if is_tensor:
        return torch.from_numpy(H_masked).to(H.device), mask
    return H_masked, mask


def generate_random_mask(
    n_vertices: int,
    mask_ratio: float = 0.5,
    seed: int = None
) -> np.ndarray:
    """
    生成随机mask索引
    
    Args:
        n_vertices: 顶点数
        mask_ratio: mask比例
        seed: 随机种子（可选）
        
    Returns:
        mask_indices: 被mask的顶点索引
    """
    if seed is not None:
        np.random.seed(seed)
    
    n_mask = int(n_vertices * mask_ratio)
    mask_indices = np.random.permutation(n_vertices)[:n_mask]
    
    return mask_indices.astype(np.int32)


def embed_phenotype(
    phenotype: Dict[str, float],
    embed_dim: int,
    target_vertices: int
) -> np.ndarray:
    """
    嵌入表型信息
    
    论文公式(2): V_C 是表型信息的嵌入
    
    Args:
        phenotype: 表型信息字典 {'age': float, 'sex': float, ...}
        embed_dim: 嵌入维度
        target_vertices: 目标顶点数（用于广播）
        
    Returns:
        V_C: (target_vertices, embed_dim) 嵌入后的表型向量
    """
    # 提取表型值
    values = []
    for key in ['age', 'sex']:
        if key in phenotype:
            values.append(phenotype[key])
        else:
            values.append(0.0)
    
    # 标准化
    values = np.array(values, dtype=np.float32)
    if 'age' in phenotype:
        values[0] = values[0] / 100.0  # 年龄归一化到 [0, 1]
    
    # 简单的线性嵌入
    n_values = len(values)
    if n_values >= embed_dim:
        embedded = values[:embed_dim]
    else:
        # 重复填充
        embedded = np.zeros(embed_dim, dtype=np.float32)
        embedded[:n_values] = values
    
    # 广播到所有顶点
    V_C = np.tile(embedded, (target_vertices, 1))
    
    return V_C


def concat_phenotype(
    H: Union[np.ndarray, Any],
    phenotype_embed: np.ndarray
) -> Union[np.ndarray, Any]:
    """
    在bottleneck处拼接表型嵌入
    
    论文公式(2): Z_L^C = Z_L ⊕ V_C
    
    Args:
        H: (B, V, C) 或 (V, C) 瓶颈特征
        phenotype_embed: (V, D) 表型嵌入
        
    Returns:
        H_concat: (B, V, C+D) 拼接后特征
    """
    is_tensor = _is_tensor(H)
    is_batched = len(H.shape) == 3
    
    if is_tensor:
        H_np = H.detach().cpu().numpy()
    else:
        H_np = H
    
    if not is_batched:
        H_np = H_np[np.newaxis, ...]
    
    B, V, C = H_np.shape
    D = phenotype_embed.shape[1]
    
    # 广播phenotype_embed到batch
    phenotype_batch = np.tile(phenotype_embed[np.newaxis, ...], (B, 1, 1))
    
    # 拼接
    H_concat = np.concatenate([H_np, phenotype_batch], axis=-1)
    
    if not is_batched:
        H_concat = H_concat[0]
    
    if is_tensor:
        return torch.from_numpy(H_concat).to(H.device)
    return H_concat


def apply_linear(
    H: Union[np.ndarray, Any],
    weight: np.ndarray,
    bias: np.ndarray = None
) -> Union[np.ndarray, Any]:
    """
    应用线性变换 (用于可视化)
    
    Args:
        H: (..., in_features) 输入
        weight: (out_features, in_features) 权重
        bias: (out_features,) 偏置（可选）
        
    Returns:
        H_out: (..., out_features) 输出
    """
    is_tensor = _is_tensor(H)
    
    if is_tensor:
        H_np = H.detach().cpu().numpy()
    else:
        H_np = H
    
    H_out = H_np @ weight.T
    if bias is not None:
        H_out = H_out + bias
    
    if is_tensor:
        return torch.from_numpy(H_out).to(H.device)
    return H_out


def relu(H: Union[np.ndarray, Any]) -> Union[np.ndarray, Any]:
    """ReLU激活函数"""
    is_tensor = _is_tensor(H)
    
    if is_tensor:
        return torch.relu(H)
    return np.maximum(H, 0)


def layer_norm(
    H: Union[np.ndarray, Any],
    eps: float = 1e-5
) -> Union[np.ndarray, Any]:
    """Layer Normalization"""
    is_tensor = _is_tensor(H)
    
    if is_tensor:
        H_np = H.detach().cpu().numpy()
    else:
        H_np = H
    
    mean = H_np.mean(axis=-1, keepdims=True)
    std = H_np.std(axis=-1, keepdims=True)
    H_norm = (H_np - mean) / (std + eps)
    
    if is_tensor:
        return torch.from_numpy(H_norm).to(H.device)
    return H_norm


def get_tensor_info(H: Union[np.ndarray, Any], name: str = "") -> Dict:
    """
    获取张量信息用于可视化标注
    
    Args:
        H: 张量
        name: 张量名称
        
    Returns:
        包含形状、统计信息的字典
    """
    if _is_tensor(H):
        H_np = H.detach().cpu().numpy()
    else:
        H_np = H
    
    shape = H_np.shape
    if len(shape) == 2:
        shape_str = f"V={shape[0]}, C={shape[1]}"
    elif len(shape) == 3:
        shape_str = f"B={shape[0]}, V={shape[1]}, C={shape[2]}"
    else:
        shape_str = str(shape)
    
    return {
        '名称': name,
        '形状': shape_str,
        '原始形状': shape,
        '均值': float(H_np.mean()),
        '标准差': float(H_np.std()),
        '最小值': float(H_np.min()),
        '最大值': float(H_np.max()),
    }
