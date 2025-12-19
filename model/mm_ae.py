# -*- coding: utf-8 -*-
"""
Masked Mesh AutoEncoder
针对mesh数据的自编码器实现，支持球谐卷积

内存优化：分块处理，8GB显存够用
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class VertexAggregateConv(nn.Module):
    """简单的顶点聚合卷积"""
    
    def __init__(self, in_ch, out_ch, bias=True):
        super().__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        
        self.linear_self = nn.Linear(in_ch, out_ch, bias=False)
        self.linear_neighbor = nn.Linear(in_ch, out_ch, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_ch))
        else:
            self.bias = None
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.linear_self.weight)
        nn.init.xavier_uniform_(self.linear_neighbor.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, x, adj_indices, adj_counts):
        h_self = self.linear_self(x)
        neighbor_mean = self._aggregate_neighbors(x, adj_indices)
        h_neighbor = self.linear_neighbor(neighbor_mean)
        out = h_self + h_neighbor
        if self.bias is not None:
            out = out + self.bias
        return out
    
    def _aggregate_neighbors(self, x, adj_indices):
        # 分块处理防止OOM
        bs, nv, nf = x.shape
        device = x.device
        result = torch.zeros_like(x)
        
        adj_clamped = adj_indices.clamp(min=0)
        valid_mask = (adj_indices >= 0).float()
        counts = valid_mask.sum(dim=1, keepdim=True).clamp(min=1)
        
        chunk_sz = 1024  
        for b in range(bs):
            for start in range(0, nv, chunk_sz):
                end = min(start + chunk_sz, nv)
                chunk_adj = adj_clamped[start:end]
                chunk_valid = valid_mask[start:end].unsqueeze(-1)
                chunk_counts = counts[start:end]
                neighbor_feats = x[b, chunk_adj]
                masked_sum = (neighbor_feats * chunk_valid).sum(dim=1)
                result[b, start:end] = masked_sum / chunk_counts
        return result


class MeshPool(nn.Module):
    """mesh池化，max pooling"""
    
    def __init__(self, use_max_pool=True):
        super().__init__()
        self.use_max_pool = use_max_pool
    
    def forward(self, x, pool_indices, pool_weights):
        bs, nv, nf = x.shape
        n_clusters = pool_indices.shape[0]
        device = x.device
        
        pooled = torch.zeros(bs, n_clusters, nf, device=device, dtype=x.dtype)
        indices_clamped = pool_indices.clamp(min=0)
        valid_mask = (pool_indices >= 0)
        
        chunk_sz = 512
        for b in range(bs):
            for start in range(0, n_clusters, chunk_sz):
                end = min(start + chunk_sz, n_clusters)
                chunk_idx = indices_clamped[start:end]
                chunk_valid = valid_mask[start:end]
                gathered = x[b, chunk_idx]
                
                if self.use_max_pool:
                    # max pooling，无效位置填-inf
                    invalid_mask = ~chunk_valid.unsqueeze(-1).expand_as(gathered)
                    gathered_masked = gathered.masked_fill(invalid_mask, float('-inf'))
                    pooled[b, start:end] = gathered_masked.max(dim=1)[0]
                    # 全无效的cluster置0（理论上不会出现）
                    all_invalid = ~chunk_valid.any(dim=1)
                    if all_invalid.any():
                        pooled[b, start:end][all_invalid] = 0.
                else:
                    chunk_w = pool_weights[start:end].unsqueeze(-1) * chunk_valid.unsqueeze(-1).float()
                    pooled[b, start:end] = (gathered * chunk_w).sum(dim=1)
        
        return pooled


class MeshUnpool(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, unpool_indices):
        bs, n_clusters, nf = x.shape
        nv = unpool_indices.shape[0]
        idx_expanded = unpool_indices.unsqueeze(0).unsqueeze(-1).expand(bs, -1, nf)
        return torch.gather(x, 1, idx_expanded)


class EncoderBlock(nn.Module):
    """编码器块，支持普通卷积和球谐卷积两种模式"""
    
    def __init__(self, in_ch, out_ch, use_sh_conv=False, L=3, max_neighbors=6):
        super().__init__()
        self.use_sh_conv = use_sh_conv
        
        if use_sh_conv:
            from .v2v_conv import Vertex2VertexConvSimplified
            self.conv1 = Vertex2VertexConvSimplified(in_ch, out_ch, L, max_neighbors)
            self.conv2 = Vertex2VertexConvSimplified(out_ch, out_ch, L, max_neighbors)
        else:
            self.conv1 = VertexAggregateConv(in_ch, out_ch)
            self.conv2 = VertexAggregateConv(out_ch, out_ch)
            
        self.norm1 = nn.LayerNorm(out_ch)
        self.norm2 = nn.LayerNorm(out_ch)
        
        if in_ch != out_ch:
            self.skip = nn.Linear(in_ch, out_ch)
        else:
            self.skip = nn.Identity()
    
    def forward(self, x, adj_indices, adj_counts, neighbor_angles=None):
        identity = self.skip(x)
        
        if self.use_sh_conv and neighbor_angles is not None:
            out = self.conv1(x, adj_indices, neighbor_angles)
            out = self.norm1(out)
            out = F.relu(out, inplace=True)
            out = self.conv2(out, adj_indices, neighbor_angles)
        else:
            out = self.conv1(x, adj_indices, adj_counts)
            out = self.norm1(out)
            out = F.relu(out, inplace=True)
            out = self.conv2(out, adj_indices, adj_counts)
            
        out = self.norm2(out)
        out = F.relu(out + identity, inplace=True)
        return out


class DecoderBlock(nn.Module):
    """解码器块"""
    
    def __init__(self, in_ch, out_ch, use_sh_conv=False, L=3, max_neighbors=6):
        super().__init__()
        self.use_sh_conv = use_sh_conv
        
        if use_sh_conv:
            from .v2v_conv import Vertex2VertexConvSimplified
            self.conv1 = Vertex2VertexConvSimplified(in_ch, out_ch, L, max_neighbors)
            self.conv2 = Vertex2VertexConvSimplified(out_ch, out_ch, L, max_neighbors)
        else:
            self.conv1 = VertexAggregateConv(in_ch, out_ch)
            self.conv2 = VertexAggregateConv(out_ch, out_ch)
            
        self.norm1 = nn.LayerNorm(out_ch)
        self.norm2 = nn.LayerNorm(out_ch)
        
        if in_ch != out_ch:
            self.skip = nn.Linear(in_ch, out_ch)
        else:
            self.skip = nn.Identity()
    
    def forward(self, x, adj_indices, adj_counts, neighbor_angles=None):
        identity = self.skip(x)
        
        if self.use_sh_conv and neighbor_angles is not None:
            out = self.conv1(x, adj_indices, neighbor_angles)
            out = self.norm1(out)
            out = F.relu(out, inplace=True)
            out = self.conv2(out, adj_indices, neighbor_angles)
        else:
            out = self.conv1(x, adj_indices, adj_counts)
            out = self.norm1(out)
            out = F.relu(out, inplace=True)
            out = self.conv2(out, adj_indices, adj_counts)
            
        out = self.norm2(out)
        out = F.relu(out + identity, inplace=True)
        return out


class MaskedMeshAutoEncoder(nn.Module):
    """
    Masked Mesh AE，两种卷积可选:
    use_sh_conv=False: 简单聚合
    use_sh_conv=True: 球谐卷积
    """
    
    def __init__(self, in_features=4, channels=[8, 16, 32, 64], mask_ratio=0.5,
                 use_phenotype=False, phenotype_dim=0, use_sh_conv=False, 
                 sh_L=3, max_neighbors=6, use_block_mask=False, 
                 block_mask_neighbors=10, use_v2_conv=False):
        super().__init__()
        self.in_features = in_features
        self.channels = channels
        self.mask_ratio = mask_ratio
        self.use_phenotype = use_phenotype
        self.phenotype_dim = phenotype_dim
        self.use_sh_conv = use_sh_conv or use_v2_conv  # 兼容老配置
        self.sh_L = sh_L
        self.max_neighbors = max_neighbors
        self.n_levels = len(channels)
        
        self.input_proj = nn.Linear(in_features, channels[0])
        
        # encoder
        self.encoder_blocks = nn.ModuleList()
        for i in range(self.n_levels):
            in_ch = channels[i-1] if i > 0 else channels[0]
            out_ch = channels[i]
            self.encoder_blocks.append(
                EncoderBlock(in_ch, out_ch, use_sh_conv=self.use_sh_conv, 
                            L=sh_L, max_neighbors=max_neighbors)
            )
        
        self.pool = MeshPool()
        
        # bottleneck
        bottleneck_in = channels[-1] + phenotype_dim if use_phenotype else channels[-1]
        self.bottleneck = nn.Sequential(
            nn.Linear(bottleneck_in, channels[-1]),
            nn.ReLU(inplace=True),
            nn.Linear(channels[-1], channels[-1])
        )
        
        # mask tokens
        self.mask_token_input = nn.Parameter(torch.zeros(1, 1, channels[0]))
        nn.init.normal_(self.mask_token_input, std=0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, channels[-1]))
        nn.init.normal_(self.mask_token, std=0.02)
        
        # decoder
        self.unpool = MeshUnpool()
        self.decoder_blocks = nn.ModuleList()
        rev_ch = channels[::-1]
        for i in range(self.n_levels):
            in_ch = rev_ch[i]
            out_ch = rev_ch[i+1] if i < self.n_levels - 1 else rev_ch[-1]
            self.decoder_blocks.append(
                DecoderBlock(in_ch, out_ch, use_sh_conv=self.use_sh_conv,
                            L=sh_L, max_neighbors=max_neighbors)
            )
        
        self.output_proj = nn.Linear(channels[0], in_features)
        self.pooling_data = None
    
    def load_pooling_maps(self, path):
        """加载预计算的pooling映射"""
        data = np.load(path)
        self.pooling_data = {}
        for key in data.files:
            arr = data[key]
            if arr.dtype in [np.int32, np.int64]:
                self.pooling_data[key] = torch.from_numpy(arr).long()
            else:
                self.pooling_data[key] = torch.from_numpy(arr).float()
    
    def _get_pooling_tensors(self, level, device):
        pool_idx = self.pooling_data[f'pool_indices_{level}'].to(device)
        pool_w = self.pooling_data[f'pool_weights_{level}'].to(device)
        unpool_idx = self.pooling_data[f'unpool_indices_{level}'].to(device)
        return pool_idx, pool_w, unpool_idx
    
    def _get_adj_tensors(self, level, device):
        key_idx = f'adj_indices_{level}'
        key_cnt = f'adj_counts_{level}'
        
        if key_idx in self.pooling_data and key_cnt in self.pooling_data:
            adj_idx = self.pooling_data[key_idx].to(device)
            adj_cnt = self.pooling_data[key_cnt].to(device)
        else:
            # fallback
            if level == 0:
                adj_idx = self.pooling_data['adj_indices_0'].to(device)
                adj_cnt = self.pooling_data['adj_counts_0'].to(device)
            else:
                nv = int(self.pooling_data['level_sizes'][level])
                adj_idx = torch.zeros(nv, 6, dtype=torch.long, device=device) - 1
                adj_cnt = torch.ones(nv, dtype=torch.long, device=device)
        return adj_idx, adj_cnt
    
    def _get_neighbor_angles(self, level, device):
        key = f'neighbor_angles_{level}'
        if key in self.pooling_data:
            return self.pooling_data[key].to(device)
        return None
    
    def generate_mask(self, n_vertices, device, adj_indices=None):
        n_mask = int(n_vertices * self.mask_ratio)
        mask_idx = torch.randperm(n_vertices, device=device)[:n_mask]
        mask = torch.zeros(n_vertices, dtype=torch.bool, device=device)
        mask[mask_idx] = True
        return mask
    
    def forward(self, x, phenotype=None, mask=None, return_mask=False):
        bs, nv, nf = x.shape
        device = x.device
        
        if self.pooling_data is None:
            raise RuntimeError("pooling maps not loaded")
        
        adj_idx_0, adj_cnt_0 = self._get_adj_tensors(0, device)
        angles_0 = self._get_neighbor_angles(0, device) if self.use_sh_conv else None
        
        if mask is None:
            mask = self.generate_mask(nv, device, adj_idx_0)
        
        h = self.input_proj(x)
        
        # 把mask位置换成可学习的token
        if mask.any():
            mask_exp = mask.unsqueeze(0).unsqueeze(-1).expand(bs, -1, h.size(-1))
            token_exp = self.mask_token_input.expand(bs, nv, -1)
            h = torch.where(mask_exp, token_exp, h)
        
        unpool_list = []
        cur_adj_idx = adj_idx_0
        cur_adj_cnt = adj_cnt_0
        cur_angles = angles_0
        
        for lvl in range(self.n_levels):
            h = self.encoder_blocks[lvl](h, cur_adj_idx, cur_adj_cnt, cur_angles)
            if lvl < self.n_levels - 1:
                pool_idx, pool_w, unpool_idx = self._get_pooling_tensors(lvl, device)
                unpool_list.append(unpool_idx)
                h = self.pool(h, pool_idx, pool_w)
                cur_adj_idx, cur_adj_cnt = self._get_adj_tensors(lvl + 1, device)
                cur_angles = self._get_neighbor_angles(lvl + 1, device) if self.use_sh_conv else None
        
        # bottleneck
        if self.use_phenotype and phenotype is not None:
            nv_btl = h.size(1)
            phe_exp = phenotype.unsqueeze(1).expand(-1, nv_btl, -1)
            h = torch.cat([h, phe_exp], dim=-1)
        
        h = self.bottleneck(h)
        
        # decoder
        for lvl in range(self.n_levels):
            if lvl > 0:
                unpool_idx = unpool_list[self.n_levels - 1 - lvl]
                h = self.unpool(h, unpool_idx)
            cur_lvl = self.n_levels - 1 - lvl
            cur_adj_idx, cur_adj_cnt = self._get_adj_tensors(cur_lvl, device)
            cur_angles = self._get_neighbor_angles(cur_lvl, device) if self.use_sh_conv else None
            h = self.decoder_blocks[lvl](h, cur_adj_idx, cur_adj_cnt, cur_angles)
        
        recon = self.output_proj(h)
        return {'recon': recon, 'mask': mask}
    
    def compute_loss(self, x, recon, mask):
        # 只算masked部分的L1
        masked_tgt = x[:, mask, :]
        masked_pred = recon[:, mask, :]
        return F.l1_loss(masked_pred, masked_tgt)
    
    def inference(self, x, phenotype=None, n_samples=10):
        """多次采样后聚合误差"""
        self.eval()
        bs, nv, nf = x.shape
        device = x.device
        
        all_errs = torch.zeros(bs, nv, device=device)
        all_cnts = torch.zeros(bs, nv, device=device)
        
        with torch.no_grad():
            for _ in range(n_samples):
                result = self.forward(x, phenotype, mask=None, return_mask=False)
                recon = result['recon']
                mask = result['mask']
                errs = torch.abs(x - recon).mean(dim=-1)
                all_errs[:, mask] += errs[:, mask]
                all_cnts[:, mask] += 1
        
        all_cnts = all_cnts.clamp(min=1)
        mean_errs = all_errs / all_cnts
        return {'vertex_errors': mean_errs, 'reconstruction': recon}


def build_model(config):
    """从config dict构建模型"""
    return MaskedMeshAutoEncoder(
        in_features=config.get('in_features', 4),
        channels=config.get('channels', [8, 16, 32, 64]),
        mask_ratio=config.get('mask_ratio', 0.5),
        use_phenotype=config.get('use_phenotype', False),
        phenotype_dim=config.get('phenotype_dim', 0),
        use_sh_conv=config.get('use_sh_conv', False),
        sh_L=config.get('sh_L', 3),
        max_neighbors=config.get('max_neighbors', 6),
        use_block_mask=config.get('use_block_mask', False),
        block_mask_neighbors=config.get('block_mask_neighbors', 10),
        use_v2_conv=config.get('use_v2_conv', False)
    )
