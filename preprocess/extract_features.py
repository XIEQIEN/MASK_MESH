
import os
import sys
import json
import argparse
import numpy as np
import nibabel as nib
from pathlib import Path


def load_gifti_surface(filepath):
    gii = nib.load(filepath)
    vertices = None
    faces = None
    for darray in gii.darrays:
        if darray.intent == nib.nifti1.intent_codes['NIFTI_INTENT_POINTSET']:
            vertices = darray.data
        elif darray.intent == nib.nifti1.intent_codes['NIFTI_INTENT_TRIANGLE']:
            faces = darray.data
    return vertices, faces


def load_gifti_shape(filepath):
    gii = nib.load(filepath)
    data = gii.darrays[0].data
    return data


def load_cifti_dscalar(filepath, n_vertices_l=None, n_vertices_r=None):
    cii = nib.load(filepath)
    data = cii.get_fdata().squeeze()
    brain_models = cii.header.get_axis(1)
    left_cortex_slice = None
    right_cortex_slice = None
    left_vertex_indices = None
    right_vertex_indices = None
    for name, idx_slice, bm in brain_models.iter_structures():
        if name == 'CIFTI_STRUCTURE_CORTEX_LEFT':
            left_cortex_slice = idx_slice
            left_vertex_indices = bm.vertex
        elif name == 'CIFTI_STRUCTURE_CORTEX_RIGHT':
            right_cortex_slice = idx_slice
            right_vertex_indices = bm.vertex
    left_data_sparse = data[left_cortex_slice] if left_cortex_slice is not None else None
    right_data_sparse = data[right_cortex_slice] if right_cortex_slice is not None else None
    if n_vertices_l is not None and left_data_sparse is not None and left_vertex_indices is not None:
        left_data = np.zeros(n_vertices_l, dtype=np.float32)
        left_data[left_vertex_indices] = left_data_sparse
    else:
        left_data = left_data_sparse
    if n_vertices_r is not None and right_data_sparse is not None and right_vertex_indices is not None:
        right_data = np.zeros(n_vertices_r, dtype=np.float32)
        right_data[right_vertex_indices] = right_data_sparse
    else:
        right_data = right_data_sparse
    return left_data, right_data


def extract_subject_data(data_root, subject_id, output_dir):
    subj_dir = Path(data_root) / subject_id
    output_path = Path(output_dir) / f"{subject_id}_raw.npz"
    
    if not subj_dir.exists():
        print(f"Error: Subject directory not found: {subj_dir}")
        return None
    
    surf_l_path = subj_dir / f"{subject_id}.L.midthickness_MSMAll.164k_fs_LR.surf.gii"
    surf_r_path = subj_dir / f"{subject_id}.R.midthickness_MSMAll.164k_fs_LR.surf.gii"
    roi_l_path = subj_dir / f"{subject_id}.L.atlasroi.164k_fs_LR.shape.gii"
    roi_r_path = subj_dir / f"{subject_id}.R.atlasroi.164k_fs_LR.shape.gii"
    thickness_path = subj_dir / f"{subject_id}.thickness_MSMAll.164k_fs_LR.dscalar.nii"
    sulc_path = subj_dir / f"{subject_id}.sulc_MSMAll.164k_fs_LR.dscalar.nii"
    myelin_path = subj_dir / f"{subject_id}.MyelinMap_BC_MSMAll.164k_fs_LR.dscalar.nii"
    curvature_path = subj_dir / f"{subject_id}.curvature_MSMAll.164k_fs_LR.dscalar.nii"
    
    required_files = [surf_l_path, surf_r_path, thickness_path, sulc_path, myelin_path, curvature_path]
    for f in required_files:
        if not f.exists():
            print(f"Error: Required file not found: {f}")
            return None
    
    print(f"Loading surface data for {subject_id}...")
    vertices_l, faces_l = load_gifti_surface(str(surf_l_path))
    vertices_r, faces_r = load_gifti_surface(str(surf_r_path))
    
    if vertices_l is None or vertices_r is None:
        print(f"Error: Could not load vertices from surface files")
        return None
    
    n_vertices_l = vertices_l.shape[0]
    n_vertices_r = vertices_r.shape[0]
    print(f"  Left hemisphere vertices: {n_vertices_l}")
    print(f"  Right hemisphere vertices: {n_vertices_r}")
    
    vertices = np.vstack([vertices_l, vertices_r])
    
    if faces_l is not None and faces_r is not None:
        faces_r_adjusted = faces_r + n_vertices_l
        faces = np.vstack([faces_l, faces_r_adjusted])
    else:
        faces = None
        print("  Warning: Faces not found in surface files")
    
    print(f"Loading ROI labels...")
    if roi_l_path.exists() and roi_r_path.exists():
        roi_l = load_gifti_shape(str(roi_l_path))
        roi_r = load_gifti_shape(str(roi_r_path))
        roi_r_adjusted = roi_r.copy()
        roi_r_adjusted[roi_r > 0] += int(roi_l.max())
        roi_labels = np.concatenate([roi_l, roi_r_adjusted])
    else:
        print("  Warning: ROI files not found, using zeros")
        roi_labels = np.zeros(vertices.shape[0], dtype=np.int32)
    
    print(f"Loading feature maps...")
    thickness_l, thickness_r = load_cifti_dscalar(str(thickness_path), n_vertices_l, n_vertices_r)
    sulc_l, sulc_r = load_cifti_dscalar(str(sulc_path), n_vertices_l, n_vertices_r)
    myelin_l, myelin_r = load_cifti_dscalar(str(myelin_path), n_vertices_l, n_vertices_r)
    curvature_l, curvature_r = load_cifti_dscalar(str(curvature_path), n_vertices_l, n_vertices_r)
    
    cifti_n_l = len(thickness_l) if thickness_l is not None else 0
    cifti_n_r = len(thickness_r) if thickness_r is not None else 0
    
    print(f"  Feature array sizes: L={cifti_n_l}, R={cifti_n_r}")
    
    assert cifti_n_l == n_vertices_l, f"Left feature size {cifti_n_l} != surface vertices {n_vertices_l}"
    assert cifti_n_r == n_vertices_r, f"Right feature size {cifti_n_r} != surface vertices {n_vertices_r}"
    
    thickness = np.concatenate([thickness_l, thickness_r]) if thickness_l is not None else np.zeros(vertices.shape[0])
    sulc = np.concatenate([sulc_l, sulc_r]) if sulc_l is not None else np.zeros(vertices.shape[0])
    myelin = np.concatenate([myelin_l, myelin_r]) if myelin_l is not None else np.zeros(vertices.shape[0])
    curvature = np.concatenate([curvature_l, curvature_r]) if curvature_l is not None else np.zeros(vertices.shape[0])
    
    features = np.stack([thickness, sulc, myelin, curvature], axis=0)
    
    nan_mask = np.isnan(features)
    if nan_mask.any():
        print(f"  Warning: Found {nan_mask.sum()} NaN values, replacing with 0")
        features = np.nan_to_num(features, nan=0.0)
    
    print(f"Output shapes:")
    print(f"  vertices: {vertices.shape}")
    print(f"  faces: {faces.shape if faces is not None else 'None'}")
    print(f"  features: {features.shape}")
    print(f"  roi_labels: {roi_labels.shape}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    np.savez_compressed(
        output_path,
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32) if faces is not None else np.array([]),
        features=features.astype(np.float32),
        roi_labels=roi_labels.astype(np.int32),
        n_vertices_left=n_vertices_l,
        n_vertices_right=n_vertices_r
    )
    
    print(f"Saved: {output_path}")
    
    return {
        'subject_id': subject_id,
        'n_vertices': vertices.shape[0],
        'n_faces': faces.shape[0] if faces is not None else 0,
        'n_features': features.shape[0],
        'n_rois': int(roi_labels.max()),
        'output_path': str(output_path)
    }


def main():
    parser = argparse.ArgumentParser(description='Extract features from GIFTI/CIFTI files')
    parser.add_argument('--data_root', type=str, required=True, help='Root directory containing subject folders')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for .npz files')
    parser.add_argument('--subjects', type=str, nargs='+', default=None, help='List of subject IDs (default: all in data_root)')
    parser.add_argument('--subjects_file', type=str, default=None, help='File containing subject IDs (one per line)')
    args = parser.parse_args()
    
    if args.subjects_file:
        with open(args.subjects_file, 'r') as f:
            subjects = [line.strip() for line in f if line.strip()]
    elif args.subjects:
        subjects = args.subjects
    else:
        subjects = [d.name for d in Path(args.data_root).iterdir() if d.is_dir()]
    
    print(f"Processing {len(subjects)} subjects...")
    
    results = []
    for subj in subjects:
        print(f"\n{'='*60}")
        print(f"Processing: {subj}")
        print('='*60)
        result = extract_subject_data(args.data_root, subj, args.output_dir)
        if result:
            results.append(result)
    
    report_path = Path(args.output_dir) / 'extraction_report.json'
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Completed: {len(results)}/{len(subjects)} subjects")
    print(f"Report saved: {report_path}")


if __name__ == '__main__':
    main()
