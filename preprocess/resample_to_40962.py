"""
================================================================================
resample_to_40962.py - 将高分辨率网格重采样到40962顶点
================================================================================
功能说明：
1. 读取extract_features.py输出的_raw.npz文件
2. 生成或加载标准icosphere (40962顶点)
3. 使用KDTree最近邻或barycentric interpolation进行重采样
4. 输出重采样后的.npz文件

重采样策略：
A. 高质量 barycentric interpolation (需要libigl，可选)
   - 对目标icosphere每个顶点找到原网格最近面
   - 使用面内barycentric坐标插值
   - 保留更多空间细节

B. 工程fallback: KDTree最近邻/KNN加权平均 (默认)
   - 使用scipy.spatial.cKDTree
   - 对每个目标顶点找k个最近原顶点
   - 使用距离倒数加权平均
   - 稳定且容错

输入：
- <subj>_raw.npz: 原始高分辨率数据

输出：
- <subj>.npz: 重采样到40962顶点的数据
- resample_report.json: 重采样质量报告

Note: KDTree方案为主要实现，libigl barycentric可作为future upgrade
================================================================================
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
import warnings


def create_icosphere(subdivisions=5):
    t = (1.0 + np.sqrt(5.0)) / 2.0
    vertices = np.array([
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]
    ], dtype=np.float64)
    vertices /= np.linalg.norm(vertices[0])
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]
    ], dtype=np.int64)
    
    def subdivide(vertices, faces):
        edge_midpoints = {}
        new_faces = []
        
        def get_midpoint(v1_idx, v2_idx):
            edge_key = tuple(sorted([v1_idx, v2_idx]))
            if edge_key in edge_midpoints:
                return edge_midpoints[edge_key]
            midpoint = (vertices[v1_idx] + vertices[v2_idx]) / 2.0
            midpoint = midpoint / np.linalg.norm(midpoint)
            new_idx = len(vertices)
            vertices = np.vstack([vertices, midpoint])
            edge_midpoints[edge_key] = new_idx
            return new_idx
        
        vertices_list = list(vertices)
        
        for face in faces:
            v0, v1, v2 = face
            
            edge_key_01 = tuple(sorted([v0, v1]))
            edge_key_12 = tuple(sorted([v1, v2]))
            edge_key_20 = tuple(sorted([v2, v0]))
            
            if edge_key_01 not in edge_midpoints:
                midpoint = (vertices_list[v0] + vertices_list[v1]) / 2.0
                midpoint = midpoint / np.linalg.norm(midpoint)
                edge_midpoints[edge_key_01] = len(vertices_list)
                vertices_list.append(midpoint)
            a = edge_midpoints[edge_key_01]
            
            if edge_key_12 not in edge_midpoints:
                midpoint = (vertices_list[v1] + vertices_list[v2]) / 2.0
                midpoint = midpoint / np.linalg.norm(midpoint)
                edge_midpoints[edge_key_12] = len(vertices_list)
                vertices_list.append(midpoint)
            b = edge_midpoints[edge_key_12]
            
            if edge_key_20 not in edge_midpoints:
                midpoint = (vertices_list[v2] + vertices_list[v0]) / 2.0
                midpoint = midpoint / np.linalg.norm(midpoint)
                edge_midpoints[edge_key_20] = len(vertices_list)
                vertices_list.append(midpoint)
            c = edge_midpoints[edge_key_20]
            
            new_faces.append([v0, a, c])
            new_faces.append([v1, b, a])
            new_faces.append([v2, c, b])
            new_faces.append([a, b, c])
        
        return np.array(vertices_list), np.array(new_faces, dtype=np.int64)
    
    for _ in range(subdivisions):
        vertices, faces = subdivide(vertices, faces)
    
    return vertices.astype(np.float32), faces.astype(np.int32)


def load_or_create_target_mesh(target_vertices=40962, cache_dir=None):
    if cache_dir is None:
        cache_dir = Path(__file__).parent / 'cache'
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    cache_file = cache_dir / f'icosphere_{target_vertices}.npz'
    
    if cache_file.exists():
        print(f"Loading cached icosphere from {cache_file}")
        data = np.load(cache_file)
        return data['vertices'], data['faces']
    
    print(f"Creating icosphere with ~{target_vertices} vertices...")
    
    subdivisions = 5
    if target_vertices <= 12:
        subdivisions = 0
    elif target_vertices <= 42:
        subdivisions = 1
    elif target_vertices <= 162:
        subdivisions = 2
    elif target_vertices <= 642:
        subdivisions = 3
    elif target_vertices <= 2562:
        subdivisions = 4
    elif target_vertices <= 10242:
        subdivisions = 5
    elif target_vertices <= 40962:
        subdivisions = 6
    else:
        subdivisions = 7
    
    vertices, faces = create_icosphere(subdivisions)
    
    print(f"Created icosphere: {vertices.shape[0]} vertices, {faces.shape[0]} faces")
    
    np.savez_compressed(cache_file, vertices=vertices, faces=faces)
    
    return vertices, faces


def resample_kdtree_knn(source_vertices, source_features, source_roi_labels, 
                        target_vertices, k=3):
    print(f"Building KDTree for {source_vertices.shape[0]} source vertices...")
    tree = cKDTree(source_vertices)
    
    print(f"Querying {k} nearest neighbors for {target_vertices.shape[0]} target vertices...")
    distances, indices = tree.query(target_vertices, k=k)
    
    if k == 1:
        resampled_features = source_features[:, indices]
        resampled_roi = source_roi_labels[indices]
        resample_distances = distances
    else:
        weights = 1.0 / (distances + 1e-8)
        weights = weights / weights.sum(axis=1, keepdims=True)
        
        n_features = source_features.shape[0]
        n_target = target_vertices.shape[0]
        resampled_features = np.zeros((n_features, n_target), dtype=np.float32)
        
        for i in range(n_target):
            neighbor_features = source_features[:, indices[i, :]]
            resampled_features[:, i] = np.sum(neighbor_features * weights[i:i+1, :], axis=1)
        
        nearest_idx = indices[:, 0]
        resampled_roi = source_roi_labels[nearest_idx]
        
        resample_distances = distances[:, 0]
    
    return resampled_features, resampled_roi, resample_distances


def try_resample_barycentric(source_vertices, source_faces, source_features,
                              source_roi_labels, target_vertices):
    try:
        import igl
        print("Using libigl for barycentric interpolation...")
        
        squared_distances, face_indices, closest_points = igl.point_mesh_squared_distance(
            target_vertices.astype(np.float64),
            source_vertices.astype(np.float64),
            source_faces.astype(np.int32)
        )
        
        n_target = target_vertices.shape[0]
        n_features = source_features.shape[0]
        resampled_features = np.zeros((n_features, n_target), dtype=np.float32)
        
        for i in range(n_target):
            face_idx = face_indices[i]
            face_verts = source_faces[face_idx]
            v0, v1, v2 = source_vertices[face_verts]
            
            p = closest_points[i]
            v0v1 = v1 - v0
            v0v2 = v2 - v0
            v0p = p - v0
            
            d00 = np.dot(v0v1, v0v1)
            d01 = np.dot(v0v1, v0v2)
            d11 = np.dot(v0v2, v0v2)
            d20 = np.dot(v0p, v0v1)
            d21 = np.dot(v0p, v0v2)
            
            denom = d00 * d11 - d01 * d01
            if abs(denom) < 1e-10:
                bary = np.array([1.0, 0.0, 0.0])
            else:
                v = (d11 * d20 - d01 * d21) / denom
                w = (d00 * d21 - d01 * d20) / denom
                u = 1.0 - v - w
                bary = np.array([u, v, w])
            
            for f in range(n_features):
                feat_vals = source_features[f, face_verts]
                resampled_features[f, i] = np.dot(bary, feat_vals)
        
        nearest_idx = face_indices
        resampled_roi = np.zeros(n_target, dtype=np.int32)
        for i in range(n_target):
            face_verts = source_faces[face_indices[i]]
            resampled_roi[i] = source_roi_labels[face_verts[0]]
        
        resample_distances = np.sqrt(squared_distances)
        
        return resampled_features, resampled_roi, resample_distances, True
        
    except ImportError:
        print("libigl not available, falling back to KDTree method")
        return None, None, None, False
    except Exception as e:
        print(f"Barycentric interpolation failed: {e}, falling back to KDTree")
        return None, None, None, False


def resample_subject(input_path, output_path, target_vertices=40962, 
                     method='kdtree', k_neighbors=3, use_barycentric=False):
    print(f"\nLoading: {input_path}")
    data = np.load(input_path)
    
    source_vertices = data['vertices']
    source_faces = data['faces'] if 'faces' in data and len(data['faces']) > 0 else None
    source_features = data['features']
    source_roi_labels = data['roi_labels']
    n_vertices_left = int(data['n_vertices_left']) if 'n_vertices_left' in data else source_vertices.shape[0] // 2
    
    print(f"Source: {source_vertices.shape[0]} vertices, {source_features.shape[0]} features")
    
    target_mesh_vertices, target_faces = load_or_create_target_mesh(target_vertices)
    
    source_center = source_vertices.mean(axis=0)
    source_scale = np.abs(source_vertices - source_center).max()
    
    normalized_source = (source_vertices - source_center) / source_scale
    normalized_target = target_mesh_vertices.copy()
    
    target_scale = np.abs(normalized_target).max()
    normalized_target = normalized_target / target_scale
    
    used_barycentric = False
    if use_barycentric and source_faces is not None and len(source_faces) > 0:
        result = try_resample_barycentric(
            normalized_source, source_faces, source_features,
            source_roi_labels, normalized_target
        )
        if result[3]:
            resampled_features, resampled_roi, resample_distances, used_barycentric = result
    
    if not used_barycentric:
        print(f"Using KDTree with k={k_neighbors} neighbors")
        resampled_features, resampled_roi, resample_distances = resample_kdtree_knn(
            normalized_source, source_features, source_roi_labels,
            normalized_target, k=k_neighbors
        )
    
    final_vertices = normalized_target * source_scale + source_center
    
    print(f"Resampled: {final_vertices.shape[0]} vertices")
    print(f"  Features shape: {resampled_features.shape}")
    print(f"  ROI labels shape: {resampled_roi.shape}")
    print(f"  Resample distance - max: {resample_distances.max():.6f}, mean: {resample_distances.mean():.6f}")
    
    target_n_left = target_vertices // 2
    
    np.savez_compressed(
        output_path,
        vertices=final_vertices.astype(np.float32),
        faces=target_faces.astype(np.int32),
        features=resampled_features.astype(np.float32),
        roi_labels=resampled_roi.astype(np.int32),
        n_vertices_left=target_n_left,
        n_vertices_right=target_vertices - target_n_left
    )
    
    print(f"Saved: {output_path}")
    
    return {
        'input_path': str(input_path),
        'output_path': str(output_path),
        'source_vertices': int(source_vertices.shape[0]),
        'target_vertices': int(final_vertices.shape[0]),
        'method': 'barycentric' if used_barycentric else 'kdtree',
        'max_resample_distance': float(resample_distances.max()),
        'mean_resample_distance': float(resample_distances.mean()),
        'std_resample_distance': float(resample_distances.std())
    }


def main():
    parser = argparse.ArgumentParser(description='Resample mesh data to target vertex count')
    parser.add_argument('--input_dir', type=str, required=True, help='Directory containing *_raw.npz files')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for resampled .npz files')
    parser.add_argument('--target_vertices', type=int, default=40962, help='Target number of vertices')
    parser.add_argument('--k_neighbors', type=int, default=3, help='Number of neighbors for KDTree interpolation')
    parser.add_argument('--use_barycentric', action='store_true', help='Try barycentric interpolation (requires libigl)')
    parser.add_argument('--subjects', type=str, nargs='+', default=None, help='Specific subjects to process')
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.subjects:
        input_files = [input_dir / f"{s}_raw.npz" for s in args.subjects]
        input_files = [f for f in input_files if f.exists()]
    else:
        input_files = list(input_dir.glob('*_raw.npz'))
    
    if not input_files:
        print(f"No input files found in {input_dir}")
        return
    
    print(f"Processing {len(input_files)} files...")
    
    reports = []
    for input_file in input_files:
        subject_id = input_file.stem.replace('_raw', '')
        output_file = output_dir / f"{subject_id}.npz"
        
        try:
            report = resample_subject(
                input_file, output_file,
                target_vertices=args.target_vertices,
                k_neighbors=args.k_neighbors,
                use_barycentric=args.use_barycentric
            )
            report['subject_id'] = subject_id
            report['status'] = 'success'
            reports.append(report)
        except Exception as e:
            print(f"Error processing {subject_id}: {e}")
            reports.append({
                'subject_id': subject_id,
                'status': 'failed',
                'error': str(e)
            })
    
    report_path = output_dir / 'resample_report.json'
    with open(report_path, 'w') as f:
        json.dump(reports, f, indent=2)
    
    successful = sum(1 for r in reports if r['status'] == 'success')
    print(f"\n{'='*60}")
    print(f"Completed: {successful}/{len(input_files)} subjects")
    print(f"Report saved: {report_path}")


if __name__ == '__main__':
    main()
