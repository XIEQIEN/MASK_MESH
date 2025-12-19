

import os
import sys
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from visual.preprocess import load_sample_data, summarize_sample, get_feature_names
from visual.mesh_ops import (
    decimate_mesh,
    build_pool_mapping,
    compute_face_normals,
    compute_face_angles,
    get_pool_level_info,
    visualize_cluster_distribution
)
from visual.mesh_layers import (
    vertex2vertex_conv,
    pool,
    unpool,
    mask_vertices,
    generate_random_mask,
    embed_phenotype,
    concat_phenotype,
    relu,
    layer_norm,
    get_tensor_info
)
from visual.mesh_render import (
    render_mesh,
    render_masked,
    render_clusters,
    render_difference_heatmap,
    render_phenotype_vector,
    render_mask_token,
    close_all_figures
)


class PipelineStep:
    """流程步骤数据结构"""
    def __init__(self, name: str, step_id: int):
        self.name = name
        self.step_id = step_id
        self.tensor_info = {}
        self.image_paths = []
        self.annotations = {}
        self.description = ""
    
    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'step_id': self.step_id,
            'tensor_info': self.tensor_info,
            'image_paths': self.image_paths,
            'annotations': self.annotations,
            'description': self.description
        }


def run_pipeline(
    sample_npz_path: str,
    pooling_maps_path: str,
    output_dir: str,
    config: Dict = None,
    model_checkpoint: str = None,
    use_model: bool = False,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    运行单样本的完整前向流程并生成可视化
    
    Args:
        sample_npz_path: 样本npz文件路径
        pooling_maps_path: 池化映射文件路径
        output_dir: 输出目录
        config: 配置字典
        model_checkpoint: 模型检查点路径（可选）
        use_model: 是否使用预训练模型（False则使用简化前向）
        verbose: 是否打印详细信息
        
    Returns:
        包含所有步骤信息的字典
    """
    # 默认配置
    if config is None:
        config = {
            'mask_ratio': 0.5,
            'channels': [16, 32, 64, 128],
            'feature_idx': 0,  # 用于可视化的特征通道
            'views': ['lateral_left', 'lateral_right', 'top'],
            'dpi': 150,
            'figsize': (15, 5)
        }
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化结果
    results = {
        'sample_path': sample_npz_path,
        'output_dir': output_dir,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'steps': [],
        'config': config
    }
    
    steps = []
    step_id = 0
    
    if verbose:
        print("=" * 60)
        print("Masked Mesh AutoEncoder 流程可视化")
        print("=" * 60)
    
    # ========== 步骤1: 加载原始数据 ==========
    if verbose:
        print(f"\n[步骤 {step_id}] 加载原始数据...")
    
    step = PipelineStep("加载原始数据", step_id)
    
    data = load_sample_data(sample_npz_path, pooling_maps_path)
    summary = summarize_sample(data)
    
    vertices = data['vertices']
    faces = data['faces']
    features = data['features']  # (C, V)
    
    step.tensor_info['vertices'] = get_tensor_info(vertices, '顶点坐标')
    step.tensor_info['faces'] = get_tensor_info(faces, '面索引')
    step.tensor_info['features'] = get_tensor_info(features, '顶点特征')
    step.annotations = summary
    step.description = f"加载样本数据，顶点数={vertices.shape[0]}, 特征数={features.shape[0]}"
    
    # 渲染原始网格
    feature_names = get_feature_names(features.shape[0])
    feature_idx = config.get('feature_idx', 0)
    
    img_path = os.path.join(output_dir, f"step{step_id:02d}_原始网格.png")
    render_mesh(
        vertices, faces, features[feature_idx],
        title=f"原始网格 - {feature_names[feature_idx]}",
        savepath=img_path,
        views=config.get('views', ['lateral_left', 'top', 'front']),
        feature_name=feature_names[feature_idx],
        annotations={'顶点数': vertices.shape[0], '面数': faces.shape[0]}
    )
    step.image_paths.append(img_path)
    close_all_figures()
    
    steps.append(step)
    step_id += 1
    
    # ========== 步骤2: 应用Mask ==========
    if verbose:
        print(f"\n[步骤 {step_id}] 应用随机Mask ({config['mask_ratio']*100:.0f}%)...")
    
    step = PipelineStep("随机Mask", step_id)
    
    n_vertices = vertices.shape[0]
    mask_ratio = config.get('mask_ratio', 0.5)
    mask_indices = generate_random_mask(n_vertices, mask_ratio, seed=42)
    
    # 特征转置为 (V, C) 格式
    H = features.T.astype(np.float32)  # (V, C)
    
    # 创建mask token（简化版：使用零向量）
    C = H.shape[1]
    mask_token = np.zeros(C, dtype=np.float32)
    
    H_masked, mask = mask_vertices(H, mask_indices, mask_token)
    
    step.tensor_info['mask_indices'] = {'数量': len(mask_indices), 'Mask比例': f'{mask_ratio*100:.1f}%'}
    step.tensor_info['H_masked'] = get_tensor_info(H_masked, 'Masked特征')
    step.annotations = {
        'Mask比例': f'{mask_ratio*100:.1f}%',
        'Mask顶点数': len(mask_indices),
        '正常顶点数': n_vertices - len(mask_indices)
    }
    step.description = f"随机遮蔽{mask_ratio*100:.0f}%的顶点，替换为可学习的mask token"
    
    img_path = os.path.join(output_dir, f"step{step_id:02d}_Mask可视化.png")
    render_masked(
        vertices, faces, mask_indices,
        title="随机Mask可视化",
        savepath=img_path,
        views=config.get('views', ['lateral_left', 'top', 'front']),
        mask_ratio=mask_ratio
    )
    step.image_paths.append(img_path)
    close_all_figures()
    
    # 渲染mask token
    img_path = os.path.join(output_dir, f"step{step_id:02d}_MaskToken.png")
    render_mask_token(mask_token, savepath=img_path)
    step.image_paths.append(img_path)
    close_all_figures()
    
    steps.append(step)
    step_id += 1
    
    # ========== 步骤3-N: 编码器前向 ==========
    if 'pooling_data' in data:
        pooling_data = data['pooling_data']
        pool_levels = get_pool_level_info(pooling_data)
        
        H_current = H_masked.copy()
        current_vertices = vertices.copy()
        current_faces = faces.copy()
        channels = config.get('channels', [16, 32, 64, 128])
        
        for level_idx, level_info in enumerate(pool_levels):
            # 卷积步骤
            if verbose:
                print(f"\n[步骤 {step_id}] 编码器块 {level_idx+1} - 卷积...")
            
            step = PipelineStep(f"编码器块{level_idx+1} - 卷积", step_id)
            
            # 获取邻接信息
            adj_key = f'adj_indices_{level_idx}'
            if adj_key in pooling_data:
                adj_indices = pooling_data[adj_key]
            else:
                # 简化：构建简单邻接
                adj_indices = np.zeros((H_current.shape[0], 6), dtype=np.int32) - 1
            
            # 应用卷积（简化版）
            H_conv = vertex2vertex_conv(H_current, adj_indices, mode='mean')
            H_conv = relu(H_conv)
            H_conv = layer_norm(H_conv)
            
            out_channels = channels[level_idx] if level_idx < len(channels) else channels[-1]
            step.tensor_info['输入'] = get_tensor_info(H_current, f'H_in (V={H_current.shape[0]})')
            step.tensor_info['输出'] = get_tensor_info(H_conv, f'H_out (V={H_conv.shape[0]})')
            step.annotations = {
                '层级': level_idx,
                '输入形状': f'V={H_current.shape[0]}, C={H_current.shape[1]}',
                '输出形状': f'V={H_conv.shape[0]}, C={H_conv.shape[1]}',
                '操作': 'Vertex2VertexConv + ReLU + LayerNorm'
            }
            step.description = f"应用顶点聚合卷积，V={H_current.shape[0]}"
            
            # 渲染当前网格（使用特征的第一个通道）
            if H_conv.shape[1] > 0:
                img_path = os.path.join(output_dir, f"step{step_id:02d}_编码器{level_idx+1}_卷积.png")
                render_mesh(
                    current_vertices, current_faces, H_conv[:, 0],
                    title=f"编码器块{level_idx+1} - 卷积后特征",
                    savepath=img_path,
                    views=['lateral_left', 'top'],
                    feature_name='特征通道0',
                    annotations=step.annotations
                )
                step.image_paths.append(img_path)
                close_all_figures()
            
            steps.append(step)
            step_id += 1
            
            # 池化步骤
            if verbose:
                print(f"\n[步骤 {step_id}] 编码器块 {level_idx+1} - 池化...")
            
            step = PipelineStep(f"编码器块{level_idx+1} - 池化", step_id)
            
            pool_indices = pooling_data[f'pool_indices_{level_idx}']
            pool_weights = pooling_data.get(f'pool_weights_{level_idx}', None)
            unpool_indices = pooling_data[f'unpool_indices_{level_idx}']
            
            H_pooled = pool(H_conv, pool_indices, pool_weights, mode='max')
            
            step.tensor_info['输入'] = get_tensor_info(H_conv, f'H_in')
            step.tensor_info['输出'] = get_tensor_info(H_pooled, f'H_pooled')
            step.annotations = {
                '层级': level_idx,
                '池化前顶点': level_info['源顶点数'],
                '池化后顶点': level_info['目标顶点数'],
                '下采样率': f"{level_info['下采样率']:.2f}x",
                '池化方式': 'Max Pooling'
            }
            step.description = f"池化: {level_info['源顶点数']} → {level_info['目标顶点数']}"
            
            # 渲染cluster分布
            cluster_info = visualize_cluster_distribution(pooling_data, level_idx)
            img_path = os.path.join(output_dir, f"step{step_id:02d}_池化{level_idx+1}_聚类.png")
            render_clusters(
                current_vertices, current_faces, cluster_info['cluster_labels'],
                title=f"池化层{level_idx+1} - 聚类分布",
                savepath=img_path,
                views=['lateral_left', 'top'],
                annotations={'聚类数': cluster_info['n_clusters']}
            )
            step.image_paths.append(img_path)
            close_all_figures()
            
            # 更新当前状态
            H_current = H_pooled
            # 更新顶点（使用cluster中心）
            if f'cluster_centers_{level_idx}' in pooling_data:
                current_vertices = pooling_data[f'cluster_centers_{level_idx}']
            else:
                # 简化：使用均匀采样
                n_new = H_pooled.shape[0]
                indices = np.linspace(0, current_vertices.shape[0]-1, n_new).astype(int)
                current_vertices = current_vertices[indices]
            
            # 重建faces
            if current_vertices.shape[0] >= 4:
                from scipy.spatial import ConvexHull
                try:
                    hull = ConvexHull(current_vertices)
                    current_faces = hull.simplices.astype(np.int32)
                except:
                    current_faces = np.array([[0, 1, 2]], dtype=np.int32)
            
            steps.append(step)
            step_id += 1
    
    # ========== 瓶颈层 + Phenotype ==========
    if verbose:
        print(f"\n[步骤 {step_id}] 瓶颈层 + 表型信息拼接...")
    
    step = PipelineStep("瓶颈层 + Phenotype拼接", step_id)
    
    phenotype = data.get('phenotype', {'age': 30.0, 'sex': 1.0})
    if not phenotype:
        phenotype = {'age': 30.0, 'sex': 1.0}
    
    # 嵌入phenotype
    phenotype_dim = 2
    V_bottleneck = H_current.shape[0]
    phenotype_embed = embed_phenotype(phenotype, phenotype_dim, V_bottleneck)
    
    # 拼接
    H_bottleneck = concat_phenotype(H_current, phenotype_embed)
    
    step.tensor_info['瓶颈特征'] = get_tensor_info(H_current, 'Z_L')
    step.tensor_info['Phenotype嵌入'] = get_tensor_info(phenotype_embed, 'V_C')
    step.tensor_info['拼接后'] = get_tensor_info(H_bottleneck, 'Z_L^C')
    step.annotations = {
        '瓶颈顶点数': V_bottleneck,
        '特征维度': H_current.shape[1],
        'Phenotype维度': phenotype_dim,
        '拼接后维度': H_bottleneck.shape[1],
        **{f'{k}': v for k, v in phenotype.items()}
    }
    step.description = f"在瓶颈处拼接表型信息: Z_L ⊕ V_C"
    
    # 渲染phenotype向量
    img_path = os.path.join(output_dir, f"step{step_id:02d}_Phenotype.png")
    render_phenotype_vector(phenotype, savepath=img_path)
    step.image_paths.append(img_path)
    close_all_figures()
    
    steps.append(step)
    step_id += 1
    
    # ========== 解码器（简化） ==========
    if verbose:
        print(f"\n[步骤 {step_id}] 解码器前向（简化）...")
    
    step = PipelineStep("解码器前向", step_id)
    
    # 简化：直接使用反池化回到原始分辨率
    H_decoded = H_bottleneck
    
    # 逐级反池化
    if 'pooling_data' in data:
        n_levels = len(pool_levels)
        for level_idx in range(n_levels - 1, -1, -1):
            unpool_indices = pooling_data[f'unpool_indices_{level_idx}']
            H_decoded = unpool(H_decoded, unpool_indices)
            # 应用简化卷积
            adj_key = f'adj_indices_{level_idx}'
            if adj_key in pooling_data:
                adj_indices = pooling_data[adj_key]
                H_decoded = vertex2vertex_conv(H_decoded, adj_indices, mode='mean')
    
    step.tensor_info['输出'] = get_tensor_info(H_decoded, '解码输出')
    step.annotations = {
        '输出顶点数': H_decoded.shape[0],
        '输出特征数': H_decoded.shape[1]
    }
    step.description = f"解码器反池化+卷积，恢复到原始分辨率"
    
    steps.append(step)
    step_id += 1
    
    # ========== 计算重建误差 ==========
    if verbose:
        print(f"\n[步骤 {step_id}] 计算重建误差...")
    
    step = PipelineStep("重建误差", step_id)
    
    # 将解码输出裁剪/填充到与原始特征相同大小
    H_original = features.T  # (V, C)
    if H_decoded.shape[0] != H_original.shape[0]:
        # 调整大小
        if H_decoded.shape[0] > H_original.shape[0]:
            H_decoded = H_decoded[:H_original.shape[0]]
        else:
            H_decoded = np.pad(H_decoded, ((0, H_original.shape[0] - H_decoded.shape[0]), (0, 0)))
    
    if H_decoded.shape[1] != H_original.shape[1]:
        # 调整通道数
        if H_decoded.shape[1] > H_original.shape[1]:
            H_decoded = H_decoded[:, :H_original.shape[1]]
        else:
            H_decoded = np.pad(H_decoded, ((0, 0), (0, H_original.shape[1] - H_decoded.shape[1])))
    
    # 计算逐顶点误差
    diff = np.abs(H_original - H_decoded)
    mae = diff.mean()
    max_err = diff.max()
    
    step.tensor_info['原始'] = get_tensor_info(H_original, '原始特征')
    step.tensor_info['重建'] = get_tensor_info(H_decoded, '重建特征')
    step.annotations = {
        '平均绝对误差(MAE)': f'{mae:.4f}',
        '最大误差': f'{max_err:.4f}',
        'Mask顶点MAE': f'{diff[mask].mean():.4f}' if mask.sum() > 0 else 'N/A'
    }
    step.description = f"计算重建误差，MAE={mae:.4f}"
    
    # 渲染差异热力图
    img_path = os.path.join(output_dir, f"step{step_id:02d}_重建误差.png")
    render_difference_heatmap(
        data['vertices'], data['faces'],
        H_original.T, H_decoded.T,  # 转回 (C, V) 格式
        title="重建误差热力图",
        savepath=img_path,
        views=['lateral_left', 'lateral_right', 'top'],
        feature_idx=feature_idx,
        annotations=step.annotations
    )
    step.image_paths.append(img_path)
    close_all_figures()
    
    steps.append(step)
    
    # ========== 汇总结果 ==========
    results['steps'] = [s.to_dict() for s in steps]
    results['summary'] = {
        '总步骤数': len(steps),
        '原始顶点数': data['vertices'].shape[0],
        '特征通道数': data['features'].shape[0],
        'Mask比例': f"{config.get('mask_ratio', 0.5)*100:.0f}%",
        '重建MAE': f'{mae:.4f}',
        '生成图像数': sum(len(s.image_paths) for s in steps)
    }
    
    # 保存结果摘要
    import json
    summary_path = os.path.join(output_dir, 'pipeline_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    
    if verbose:
        print("\n" + "=" * 60)
        print("流程完成!")
        print(f"输出目录: {output_dir}")
        print(f"总步骤数: {len(steps)}")
        print(f"生成图像: {results['summary']['生成图像数']}张")
        print("=" * 60)
    
    return results


def run_pipeline_with_model(
    sample_npz_path: str,
    pooling_maps_path: str,
    model_checkpoint: str,
    output_dir: str,
    config: Dict = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    使用预训练模型运行流程
    
    Args:
        sample_npz_path: 样本路径
        pooling_maps_path: 池化映射路径
        model_checkpoint: 模型检查点路径
        output_dir: 输出目录
        config: 配置
        verbose: 是否打印
        
    Returns:
        结果字典
    """
    # 加载模型
    from model.mm_ae import build_model
    import yaml
    
    # 读取配置
    if config is None:
        config_path = PROJECT_ROOT / 'configs' / 'config.yaml'
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
        else:
            config = {}
    
    model_config = config.get('model', {})
    model = build_model(model_config)
    model.load_pooling_maps(pooling_maps_path)
    
    # 加载权重
    if os.path.exists(model_checkpoint):
        checkpoint = torch.load(model_checkpoint, map_location='cpu')
        model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
        if verbose:
            print(f"已加载模型: {model_checkpoint}")
    
    model.eval()
    
    # 加载数据
    data = load_sample_data(sample_npz_path, pooling_maps_path)
    features = data['features'].T  # (V, C)
    
    # 准备输入
    x = torch.from_numpy(features).unsqueeze(0).float()  # (1, V, C)
    
    # 前向
    with torch.no_grad():
        result = model(x)
    
    recon = result['recon'].numpy()[0]  # (V, C)
    mask = result['mask'].numpy()  # (V,)
    
    # 计算误差
    diff = np.abs(features - recon)
    
    # 保存结果
    os.makedirs(output_dir, exist_ok=True)
    
    # 渲染
    img_path = os.path.join(output_dir, "重建误差_模型.png")
    render_difference_heatmap(
        data['vertices'], data['faces'],
        features.T, recon.T,
        title="模型重建误差",
        savepath=img_path
    )
    
    return {
        'reconstruction': recon,
        'mask': mask,
        'mae': diff.mean(),
        'image_path': img_path
    }


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='运行单样本可视化流程')
    parser.add_argument('--sample', type=str, required=True, help='样本npz路径')
    parser.add_argument('--pooling', type=str, required=True, help='池化映射路径')
    parser.add_argument('--output', type=str, required=True, help='输出目录')
    parser.add_argument('--mask-ratio', type=float, default=0.5, help='Mask比例')
    
    args = parser.parse_args()
    
    config = {
        'mask_ratio': args.mask_ratio,
        'channels': [16, 32, 64, 128],
        'feature_idx': 0,
        'views': ['lateral_left', 'top', 'front'],
        'dpi': 150
    }
    
    run_pipeline(
        sample_npz_path=args.sample,
        pooling_maps_path=args.pooling,
        output_dir=args.output,
        config=config,
        verbose=True
    )
