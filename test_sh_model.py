# -*- coding: utf-8 -*-
"""测试球谐卷积模型"""
import torch
import sys
sys.path.insert(0, 'E:/20251018project/Masked_Mesh')
from model.mm_ae import MaskedMeshAutoEncoder

def test_model(use_sh_conv=False):
    name = "SH Conv" if use_sh_conv else "Standard"
    print(f'\n--- {name} ---')
    
    model = MaskedMeshAutoEncoder(
        in_features=4, channels=[8, 16, 32, 64], 
        use_sh_conv=use_sh_conv, sh_L=3, max_neighbors=7
    )
    model.load_pooling_maps('E:/20251018project/Masked_Mesh/data/processed/pooling_maps_sh.npz')
    
    n = sum(p.numel() for p in model.parameters())
    print(f'Params: {n:,}')
    
    x = torch.randn(1, 40962, 4)
    with torch.no_grad():
        result = model(x)
        recon, mask = result['recon'], result['mask']
        print(f'In: {x.shape}, Out: {recon.shape}, Masked: {mask.sum().item()}')
        err = torch.abs(x[:, mask, :] - recon[:, mask, :]).mean()
        print(f'Recon error: {err.item():.4f}')
    return True

if __name__ == '__main__':
    print('='*50)
    print('Test SH Conv Model')
    print('='*50)
    test_model(False)
    test_model(True)
    print('\nDone!')
