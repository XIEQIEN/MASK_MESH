# -*- coding: utf-8 -*-
"""
V2V卷积实现 - 基于球谐函数
参考Lei et al. (2023)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .spherical_harmonics import SphericalHarmonicsFilter, spherical_harmonic_real


class Vertex2FacetConv(nn.Module):
    """顶点到面的卷积"""
    
    def __init__(self, in_ch, out_ch, L=3):
        super().__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.L = L
        self.sh_filter = SphericalHarmonicsFilter(in_ch, out_ch, L)
        
        # 固定角度（重心坐标对应的方向）
        self.register_buffer('vertex_angles', torch.tensor([
            [np.pi/2, 0.0],      # v1
            [np.pi/2, np.pi/2],  # v2  
            [0.0, 0.0]           # v3
        ], dtype=torch.float32))
    
    def forward(self, h_vertex, faces):
        bs, nv, in_ch = h_vertex.shape
        nf = faces.shape[0]
        device = h_vertex.device
        
        v_idx = faces.long()
        h_v1 = h_vertex[:, v_idx[:, 0], :]
        h_v2 = h_vertex[:, v_idx[:, 1], :]
        h_v3 = h_vertex[:, v_idx[:, 2], :]
        
        # 应用滤波器
        t1, p1 = self.vertex_angles[0, 0], self.vertex_angles[0, 1]
        t2, p2 = self.vertex_angles[1, 0], self.vertex_angles[1, 1]
        t3, p3 = self.vertex_angles[2, 0], self.vertex_angles[2, 1]
        
        f1 = self.sh_filter(t1.expand(nf), p1.expand(nf))
        f2 = self.sh_filter(t2.expand(nf), p2.expand(nf))
        f3 = self.sh_filter(t3.expand(nf), p3.expand(nf))
        
        out1 = torch.einsum('bfi,foi->bfo', h_v1, f1)
        out2 = torch.einsum('bfi,foi->bfo', h_v2, f2)
        out3 = torch.einsum('bfi,foi->bfo', h_v3, f3)
        
        return out1 + out2 + out3


class Facet2VertexConv(nn.Module):
    """面到顶点的卷积"""
    
    def __init__(self, in_ch, out_ch, L=3):
        super().__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.L = L
        self.sh_filter = SphericalHarmonicsFilter(in_ch, out_ch, L)
    
    def forward(self, h_facet, vertex_to_faces, face_angles):
        bs, nf, in_ch = h_facet.shape
        nv, max_adj = vertex_to_faces.shape
        device = h_facet.device
        
        theta = face_angles[:, 0]
        phi = face_angles[:, 1]
        face_filters = self.sh_filter(theta, phi)
        
        h_filtered = torch.einsum('bfi,foi->bfo', h_facet, face_filters)
        
        v2f_valid = vertex_to_faces >= 0
        v2f_clamped = vertex_to_faces.clamp(min=0)
        
        v2f_exp = v2f_clamped.unsqueeze(0).unsqueeze(-1).expand(bs, -1, -1, self.out_channels)
        
        gathered = torch.gather(
            h_filtered.unsqueeze(1).expand(-1, nv, -1, -1),
            dim=2, index=v2f_exp
        )
        
        mask = v2f_valid.unsqueeze(0).unsqueeze(-1).expand_as(gathered).float()
        gathered = gathered * mask
        
        counts = v2f_valid.sum(dim=1, keepdim=True).unsqueeze(0).unsqueeze(-1).float().clamp(min=1)
        h_vertex = gathered.sum(dim=2) / counts.squeeze(2)
        
        return h_vertex


class Vertex2VertexConv(nn.Module):
    """完整的V2V卷积 = V2F + F2V"""
    
    def __init__(self, in_ch, out_ch, L=3, bias=True):
        super().__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.L = L
        
        mid_ch = out_ch
        self.v2f = Vertex2FacetConv(in_ch, mid_ch, L)
        self.f2v = Facet2VertexConv(mid_ch, out_ch, L)
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_ch))
        else:
            self.bias = None
    
    def forward(self, h, faces, vertex_to_faces, face_angles):
        h_facet = self.v2f(h, faces)
        h_out = self.f2v(h_facet, vertex_to_faces, face_angles)
        if self.bias is not None:
            h_out = h_out + self.bias
        return h_out


class Vertex2VertexConvSimplified(nn.Module):
    """简化版V2V，使用预计算的角度编码"""
    
    def __init__(self, in_ch, out_ch, L=3, max_neighbors=6, bias=True):
        super().__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.L = L
        self.max_neighbors = max_neighbors
        
        n_harm = (L + 1) ** 2  # L=3时为16
        
        self.linear_self = nn.Linear(in_ch, out_ch, bias=False)
        self.sh_coeffs = nn.Parameter(torch.randn(n_harm, in_ch, out_ch) * 0.02)
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_ch))
        else:
            self.bias = None
        self._init_params()
    
    def _init_params(self):
        nn.init.xavier_uniform_(self.linear_self.weight)
        nn.init.normal_(self.sh_coeffs, std=0.02)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, h, adj_indices, neighbor_angles):
        bs, nv, in_ch = h.shape
        device = h.device
        
        actual_k = neighbor_angles.shape[1]
        
        h_self = self.linear_self(h)
        
        theta = neighbor_angles[:, :, 0]
        phi = neighbor_angles[:, :, 1]
        
        # 计算球谐基
        sh_list = []
        for l in range(self.L + 1):
            for m in range(-l, l + 1):
                sh_lm = spherical_harmonic_real(l, m, theta.flatten(), phi.flatten())
                sh_list.append(sh_lm)
        
        sh_vals = torch.stack(sh_list, dim=-1).view(nv, actual_k, -1)
        
        valid = adj_indices >= 0
        adj_clamped = adj_indices.clamp(min=0)
        h_neighbors = h[:, adj_clamped, :]
        
        # 方向相关权重
        dir_w = torch.einsum('vkh,hio->vkio', sh_vals, self.sh_coeffs)
        h_weighted = torch.einsum('bvki,vkio->bvko', h_neighbors, dir_w)
        
        # mask无效邻居
        valid_exp = valid.unsqueeze(0).unsqueeze(-1).float()
        h_weighted = h_weighted * valid_exp
        
        counts = valid.sum(dim=1, keepdim=True).unsqueeze(0).unsqueeze(-1).float().clamp(min=1)
        h_agg = h_weighted.sum(dim=2) / counts.squeeze(2)
        
        out = h_self + h_agg
        if self.bias is not None:
            out = out + self.bias
        return out


def compute_face_angles(vertices, faces):
    """计算每个面法向量的球面角度"""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    
    e1 = v1 - v0
    e2 = v2 - v0
    normals = np.cross(e1, e2)
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)
    
    x, y, z = normals[:, 0], normals[:, 1], normals[:, 2]
    theta = np.arccos(np.clip(z, -1, 1))
    phi = np.arctan2(y, x)
    
    return np.stack([theta, phi], axis=1).astype(np.float32)


def compute_neighbor_angles(vertices, adj_indices):
    """计算邻居相对角度（用于球谐卷积）"""
    nv, max_k = adj_indices.shape
    angles = np.zeros((nv, max_k, 2), dtype=np.float32)
    
    for v in range(nv):
        pos = vertices[v]
        z_axis = pos / (np.linalg.norm(pos) + 1e-8)
        
        # 构建局部坐标系
        if abs(z_axis[0]) < 0.9:
            x_axis = np.cross(z_axis, np.array([1, 0, 0]))
        else:
            x_axis = np.cross(z_axis, np.array([0, 1, 0]))
        x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-8)
        y_axis = np.cross(z_axis, x_axis)
        
        for k in range(max_k):
            n_idx = adj_indices[v, k]
            if n_idx < 0:
                continue
            
            n_pos = vertices[n_idx]
            rel = n_pos - pos
            rel = rel / (np.linalg.norm(rel) + 1e-8)
            
            lx = np.dot(rel, x_axis)
            ly = np.dot(rel, y_axis)
            lz = np.dot(rel, z_axis)
            
            angles[v, k, 0] = np.arccos(np.clip(lz, -1, 1))
            angles[v, k, 1] = np.arctan2(ly, lx)
    
    return angles


def build_vertex_to_faces(n_vertices, faces):
    """构建顶点到面的映射"""
    v2f = [[] for _ in range(n_vertices)]
    for i, face in enumerate(faces):
        for v in face:
            v2f[v].append(i)
    
    max_adj = max(len(lst) for lst in v2f)
    result = np.full((n_vertices, max_adj), -1, dtype=np.int64)
    for v, lst in enumerate(v2f):
        result[v, :len(lst)] = lst
    return result
