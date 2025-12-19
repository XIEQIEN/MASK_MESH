# -*- coding: utf-8 -*-
"""
构建网格池化/反池化映射
使用KMeans聚类创建多级下采样映射 (40962->20481->10240->5120->2560)
"""
import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent.parent / 'model'))


def build_pooling_level_kmeans(vertices, n_clusters, random_state=42):
    print(f"  KMeans: {vertices.shape[0]} -> {n_clusters}")
    
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters, random_state=random_state,
        batch_size=min(10000, vertices.shape[0]), max_iter=100, n_init=3
    )
    labels = kmeans.fit_predict(vertices)
    centers = kmeans.cluster_centers_
    
    pool_map = {}
    for idx, lbl in enumerate(labels):
        if lbl not in pool_map:
            pool_map[lbl] = []
        pool_map[lbl].append(idx)
    
    max_size = max(len(v) for v in pool_map.values())
    pool_indices = np.full((n_clusters, max_size), -1, dtype=np.int32)
    pool_weights = np.zeros((n_clusters, max_size), dtype=np.float32)
    
    for cid, vidx in pool_map.items():
        n = len(vidx)
        pool_indices[cid, :n] = vidx
        pool_weights[cid, :n] = 1.0 / n
    
    return {
        'pool_indices': pool_indices,
        'pool_weights': pool_weights,
        'unpool_indices': labels.astype(np.int32),
        'cluster_centers': centers.astype(np.float32),
        'n_source': vertices.shape[0],
        'n_target': n_clusters
    }


def compute_neighbor_angles_for_vertices(vertices, adj_indices, adj_counts, max_neighbors):
    """计算球谐函数卷积所需的邻居角度(theta,phi)"""
    N = vertices.shape[0]
    angles = np.zeros((N, max_neighbors, 2), dtype=np.float32)
    
    for i in range(N):
        n_nbr = adj_counts[i]
        if n_nbr == 0:
            continue
        
        center = vertices[i]
        normal = center / (np.linalg.norm(center) + 1e-8)
        
        # 局部切平面
        up = np.array([0., 0., 1.])
        if abs(np.dot(normal, up)) > 0.9:
            up = np.array([1., 0., 0.])
        
        t1 = up - np.dot(up, normal) * normal
        t1 = t1 / (np.linalg.norm(t1) + 1e-8)
        t2 = np.cross(normal, t1)
        
        for j in range(n_nbr):
            nbr_idx = adj_indices[i, j]
            if nbr_idx < 0:
                continue
            
            d = vertices[nbr_idx] - center
            dist = np.linalg.norm(d)
            if dist < 1e-8:
                continue
            d = d / dist
            
            x, y, z = np.dot(d, t1), np.dot(d, t2), np.dot(d, normal)
            theta = np.arccos(np.clip(z, -1., 1.))
            phi = np.arctan2(y, x)
            if phi < 0:
                phi += 2 * np.pi
            
            angles[i, j, 0] = theta
            angles[i, j, 1] = phi
    
    return angles


def build_adjacency_from_vertices_kdtree(vertices, k=7):
    """用KNN构建邻接关系"""
    tree = cKDTree(vertices)
    _, indices = tree.query(vertices, k=k+1)
    adj_indices = indices[:, 1:].astype(np.int32)
    adj_counts = np.full(vertices.shape[0], k, dtype=np.int32)
    return adj_indices, adj_counts


def build_adjacency_from_faces(n_vertices, faces):
    adj = [set() for _ in range(n_vertices)]
    for f in faces:
        v0, v1, v2 = f
        adj[v0].update([v1, v2])
        adj[v1].update([v0, v2])
        adj[v2].update([v0, v1])
    
    max_nbr = max(len(a) for a in adj)
    adj_indices = np.full((n_vertices, max_nbr), -1, dtype=np.int32)
    adj_counts = np.zeros(n_vertices, dtype=np.int32)
    
    for i, a in enumerate(adj):
        nbrs = sorted(list(a))
        adj_counts[i] = len(nbrs)
        adj_indices[i, :len(nbrs)] = nbrs
    
    return adj_indices, adj_counts


def build_pooling_maps(template_npz_path, output_path, n_levels=4, 
                       pool_factor=2, random_state=42, compute_sh_angles=True):
    """构建池化映射"""
    print(f"Loading template: {template_npz_path}")
    data = np.load(template_npz_path)
    vertices = data['vertices']
    faces = data['faces']
    nv = vertices.shape[0]
    print(f"Mesh: {nv} vertices, {faces.shape[0]} faces")
    
    adj_indices, adj_counts = build_adjacency_from_faces(nv, faces)
    max_nbr_0 = adj_indices.shape[1]
    
    pooling_maps = {
        'n_levels': n_levels,
        'pool_factor': pool_factor,
        'level_sizes': [nv],
        'adj_indices_0': adj_indices,
        'adj_counts_0': adj_counts,
        'max_neighbors_0': max_nbr_0
    }
    
    if compute_sh_angles:
        print("Computing neighbor angles for level 0...")
        pooling_maps['neighbor_angles_0'] = compute_neighbor_angles_for_vertices(
            vertices, adj_indices, adj_counts, max_nbr_0)
    
    curr_verts = vertices.copy()
    curr_n = nv
    
    for lvl in range(n_levels):
        print(f"\nLevel {lvl}...")
        target_n = max(curr_n // pool_factor, 100)
        
        lmap = build_pooling_level_kmeans(curr_verts, target_n, random_state + lvl)
        
        pooling_maps[f'pool_indices_{lvl}'] = lmap['pool_indices']
        pooling_maps[f'pool_weights_{lvl}'] = lmap['pool_weights']
        pooling_maps[f'unpool_indices_{lvl}'] = lmap['unpool_indices']
        pooling_maps[f'cluster_centers_{lvl}'] = lmap['cluster_centers']
        pooling_maps['level_sizes'].append(target_n)
        
        # adjacency for pooled level
        next_lvl = lvl + 1
        pooled_v = lmap['cluster_centers']
        k = min(7, target_n - 1)
        adj_p, adj_c = build_adjacency_from_vertices_kdtree(pooled_v, k)
        pooling_maps[f'adj_indices_{next_lvl}'] = adj_p
        pooling_maps[f'adj_counts_{next_lvl}'] = adj_c
        pooling_maps[f'max_neighbors_{next_lvl}'] = k
        
        if compute_sh_angles:
            pooling_maps[f'neighbor_angles_{next_lvl}'] = compute_neighbor_angles_for_vertices(
                pooled_v, adj_p, adj_c, k)
        
        curr_verts = lmap['cluster_centers']
        curr_n = target_n
        print(f"  {lmap['n_source']} -> {lmap['n_target']}")
    
    pooling_maps['level_sizes'] = np.array(pooling_maps['level_sizes'], dtype=np.int32)
    
    print(f"\nSaving to {output_path}")
    np.savez_compressed(output_path, **pooling_maps)
    
    report = {
        'n_levels': n_levels,
        'level_sizes': pooling_maps['level_sizes'].tolist(),
        'method': 'kmeans'
    }
    with open(Path(output_path).parent / 'pooling_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    return pooling_maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--template_npz', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--n_levels', type=int, default=4)
    parser.add_argument('--pool_factor', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no_sh_angles', action='store_true')
    args = parser.parse_args()
    
    build_pooling_maps(args.template_npz, args.output, args.n_levels,
                       args.pool_factor, args.seed, not args.no_sh_angles)


if __name__ == '__main__':
    main()
