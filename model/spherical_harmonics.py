# -*- coding: utf-8 -*-
"""
球谐函数实现
用于mesh卷积中的方向感知特征聚合
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from functools import lru_cache


def associated_legendre(l, m, x):
    """关联勒让德多项式 P_l^m(x)"""
    m_abs = abs(m)
    
    # P_m^m
    pmm = torch.ones_like(x)
    if m_abs > 0:
        somx2 = torch.sqrt((1 - x) * (1 + x))
        fact = 1.0
        for i in range(1, m_abs + 1):
            pmm = pmm * (-fact) * somx2
            fact += 2.0
    
    if l == m_abs:
        result = pmm
    else:
        pmmp1 = x * (2 * m_abs + 1) * pmm
        if l == m_abs + 1:
            result = pmmp1
        else:
            pll = torch.zeros_like(x)
            for ll in range(m_abs + 2, l + 1):
                pll = ((2 * ll - 1) * x * pmmp1 - (ll + m_abs - 1) * pmm) / (ll - m_abs)
                pmm = pmmp1
                pmmp1 = pll
            result = pll
    
    # 负m
    if m < 0:
        factor = 1.0
        for i in range(l - m_abs + 1, l + m_abs + 1):
            factor /= i
        if m_abs % 2 == 1:
            factor = -factor
        result = result * factor
    
    return result


def spherical_harmonic_real(l, m, theta, phi):
    """实球谐函数 Y_l^m"""
    m_abs = abs(m)
    
    def factorial_ratio(l, m):
        r = 1.0
        for i in range(l - m + 1, l + m + 1):
            r /= i
        return r
    
    K = math.sqrt((2*l + 1) / (4*math.pi) * factorial_ratio(l, m_abs))
    
    cos_t = torch.cos(theta)
    P = associated_legendre(l, m_abs, cos_t)
    
    if m > 0:
        return math.sqrt(2) * K * torch.cos(m * phi) * P
    elif m < 0:
        return math.sqrt(2) * K * torch.sin(m_abs * phi) * P
    else:
        return K * P


class SphericalHarmonicsBasis(nn.Module):
    """球谐基，L阶共(L+1)^2个"""
    
    def __init__(self, L=3):
        super().__init__()
        self.L = L
        self.n_basis = (L + 1) ** 2
        
        l_list, m_list = [], []
        for l in range(L + 1):
            for m in range(-l, l + 1):
                l_list.append(l)
                m_list.append(m)
        
        self.register_buffer('l_indices', torch.tensor(l_list, dtype=torch.long))
        self.register_buffer('m_indices', torch.tensor(m_list, dtype=torch.long))
    
    def forward(self, theta, phi):
        orig_shape = theta.shape
        theta_flat = theta.reshape(-1)
        phi_flat = phi.reshape(-1)
        
        N = theta_flat.shape[0]
        basis = torch.zeros(N, self.n_basis, device=theta.device, dtype=theta.dtype)
        
        for idx in range(self.n_basis):
            l = int(self.l_indices[idx])
            m = int(self.m_indices[idx])
            basis[:, idx] = spherical_harmonic_real(l, m, theta_flat, phi_flat)
        
        if len(orig_shape) > 1:
            basis = basis.reshape(*orig_shape, self.n_basis)
        return basis

class SphericalHarmonicsFilter(nn.Module):
    """球谐滤波器，用于方向相关的特征变换"""
    
    def __init__(self, in_ch, out_ch, L=3):
        super().__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.L = L
        self.n_basis = (L + 1) ** 2
        
        self.coeffs = nn.Parameter(torch.randn(self.n_basis, in_ch, out_ch) * 0.02)
        self.sh_basis = SphericalHarmonicsBasis(L)
    
    def forward(self, theta, phi):
        basis = self.sh_basis(theta, phi)  # [N, n_basis]
        return torch.einsum('nb,bio->nio', basis, self.coeffs)


# 下面是V2F和F2V的实现，主要逻辑在v2v_conv.py里

class Vertex2FacetConv(nn.Module):
    def __init__(self, in_ch, out_ch, L=3):
        super().__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.filter = SphericalHarmonicsFilter(in_ch, out_ch, L)
    
    def forward(self, h_vertex, faces, vertex_angles):
        bs = h_vertex.shape[0]
        nf = faces.shape[0]
        
        v0, v1, v2 = faces[:, 0], faces[:, 1], faces[:, 2]
        h0 = h_vertex[:, v0]
        h1 = h_vertex[:, v1]
        h2 = h_vertex[:, v2]
        
        t0, p0 = vertex_angles[:, 0, 0], vertex_angles[:, 0, 1]
        t1, p1 = vertex_angles[:, 1, 0], vertex_angles[:, 1, 1]
        t2, p2 = vertex_angles[:, 2, 0], vertex_angles[:, 2, 1]
        
        F0, F1, F2 = self.filter(t0, p0), self.filter(t1, p1), self.filter(t2, p2)
        
        return (torch.einsum('bfi,fio->bfo', h0, F0) +
                torch.einsum('bfi,fio->bfo', h1, F1) +
                torch.einsum('bfi,fio->bfo', h2, F2))


class Facet2VertexConv(nn.Module):
    def __init__(self, in_ch, out_ch, L=3):
        super().__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.filter = SphericalHarmonicsFilter(in_ch, out_ch, L)
    
    def forward(self, h_facet, vertex_to_faces, face_angles, valid_mask=None):
        bs = h_facet.shape[0]
        nv = vertex_to_faces.shape[0]
        max_adj = vertex_to_faces.shape[1]
        
        if valid_mask is None:
            valid_mask = vertex_to_faces >= 0
        
        safe_idx = vertex_to_faces.clamp(min=0)
        h_adj = h_facet[:, safe_idx]
        
        theta = face_angles[:, :, 0].reshape(-1)
        phi = face_angles[:, :, 1].reshape(-1)
        
        F_w = self.filter(theta, phi)
        F_w = F_w.reshape(nv, max_adj, self.in_channels, self.out_channels)
        
        h_filt = torch.einsum('bvai,vaio->bvao', h_adj, F_w)
        h_filt = h_filt * valid_mask.unsqueeze(0).unsqueeze(-1).float()
        
        n_neigh = valid_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        return h_filt.sum(dim=2) / n_neigh.unsqueeze(0)


class Vertex2VertexConv(nn.Module):
    def __init__(self, in_ch, out_ch, L=3, mid_ch=None):
        super().__init__()
        self.in_channels = in_ch
        self.out_channels = out_ch
        
        if mid_ch is None:
            mid_ch = (in_ch + out_ch) // 2
        self.mid_channels = mid_ch
        
        self.v2f = Vertex2FacetConv(in_ch, mid_ch, L)
        self.f2v = Facet2VertexConv(mid_ch, out_ch, L)
    
    def forward(self, h, faces, v2f_angles, vertex_to_faces, f2v_angles, valid_mask=None):
        h_f = self.v2f(h, faces, v2f_angles)
        return self.f2v(h_f, vertex_to_faces, f2v_angles, valid_mask)


# 几何信息预计算

def compute_barycentric_angles(vertices, faces):
    """计算面内顶点的重心坐标角度"""
    nf = faces.shape[0]
    angles = np.zeros((nf, 3, 2), dtype=np.float32)
    
    for i in range(nf):
        v0, v1, v2 = faces[i]
        p0, p1, p2 = vertices[v0], vertices[v1], vertices[v2]
        
        center = (p0 + p1 + p2) / 3.0
        center = center / (np.linalg.norm(center) + 1e-8)
        
        z_axis = center
        d0 = p0 - np.dot(p0, center) * center
        d0_norm = np.linalg.norm(d0)
        
        if d0_norm > 1e-8:
            x_axis = d0 / d0_norm
        else:
            x_axis = np.cross(z_axis, np.array([1., 0., 0.]))
            if np.linalg.norm(x_axis) < 1e-8:
                x_axis = np.cross(z_axis, np.array([0., 1., 0.]))
            x_axis = x_axis / np.linalg.norm(x_axis)
        
        y_axis = np.cross(z_axis, x_axis)
        
        for j, pi in enumerate([p0, p1, p2]):
            rel = pi - center
            rel_t = rel - np.dot(rel, z_axis) * z_axis
            rel_norm = np.linalg.norm(rel_t)
            
            if rel_norm > 1e-8:
                rel_t = rel_t / rel_norm
                cos_phi = np.clip(np.dot(rel_t, x_axis), -1, 1)
                sin_phi = np.clip(np.dot(rel_t, y_axis), -1, 1)
                phi = np.arctan2(sin_phi, cos_phi)
                cos_theta = np.clip(np.dot(pi / (np.linalg.norm(pi) + 1e-8), z_axis), -1, 1)
                theta = np.arccos(cos_theta)
            else:
                theta, phi = 0., 0.
            
            angles[i, j, 0] = theta
            angles[i, j, 1] = phi
    
    return angles


def compute_face_normal_angles(vertices, faces):
    """计算顶点邻接面的法向角度"""
    nv = vertices.shape[0]
    nf = faces.shape[0]
    
    # 面法向
    face_normals = np.zeros((nf, 3), dtype=np.float32)
    for i in range(nf):
        v0, v1, v2 = faces[i]
        e1 = vertices[v1] - vertices[v0]
        e2 = vertices[v2] - vertices[v0]
        n = np.cross(e1, e2)
        norm = np.linalg.norm(n)
        if norm > 1e-8:
            face_normals[i] = n / norm
    
    # 顶点到面
    vf = [[] for _ in range(nv)]
    for i, face in enumerate(faces):
        for v in face:
            vf[v].append(i)
    
    max_adj = max(len(x) for x in vf)
    
    v2f = np.full((nv, max_adj), -1, dtype=np.int64)
    f_angles = np.zeros((nv, max_adj, 2), dtype=np.float32)
    valid = np.zeros((nv, max_adj), dtype=bool)
    
    for vi in range(nv):
        adj = vf[vi]
        n_adj = len(adj)
        if n_adj == 0:
            continue
        
        v2f[vi, :n_adj] = adj
        valid[vi, :n_adj] = True
        
        v_pos = vertices[vi]
        v_n = v_pos / (np.linalg.norm(v_pos) + 1e-8)
        
        if abs(v_n[0]) < 0.9:
            x_axis = np.cross(v_n, np.array([1., 0., 0.]))
        else:
            x_axis = np.cross(v_n, np.array([0., 1., 0.]))
        x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-8)
        y_axis = np.cross(v_n, x_axis)
        
        for j, fi in enumerate(adj):
            fn = face_normals[fi]
            proj = fn - np.dot(fn, v_n) * v_n
            proj_norm = np.linalg.norm(proj)
            
            if proj_norm > 1e-8:
                proj = proj / proj_norm
                phi = np.arctan2(np.dot(proj, y_axis), np.dot(proj, x_axis))
            else:
                phi = 0.
            
            theta = np.arccos(np.clip(np.dot(fn, v_n), -1, 1))
            f_angles[vi, j, 0] = theta
            f_angles[vi, j, 1] = phi
    
    return v2f, f_angles, valid


def precompute_geometric_info(vertices, faces):
    """预计算所有几何信息"""
    print("computing v2f angles...")
    v2f_angles = compute_barycentric_angles(vertices, faces)
    
    print("computing f2v angles...")
    vtf, f2v_angles, valid = compute_face_normal_angles(vertices, faces)
    
    return {
        'v2f_angles': v2f_angles,
        'vertex_to_faces': vtf,
        'f2v_angles': f2v_angles,
        'valid_mask': valid,
        'faces': faces,
    }


if __name__ == '__main__':
    # 简单测试
    print("testing SH basis...")
    sh = SphericalHarmonicsBasis(L=3)
    theta = torch.tensor([0., np.pi/4, np.pi/2, np.pi])
    phi = torch.tensor([0., np.pi/4, np.pi/2, np.pi])
    
    basis = sh(theta, phi)
    print(f"basis shape: {basis.shape}")
    
    filt = SphericalHarmonicsFilter(32, 64, L=3)
    F = filt(theta, phi)
    print(f"filter shape: {F.shape}")
    
    print("done")
