import os

pred_dir = '/scratch2/public_scratch/toponav/indoor-topo-loc/exps/swayam/cnodes_out_baseline/replica_low_room0_cg-detector_2025-05-06-12-57-39.353768'

pcd_path = os.path.join(pred_dir, 'point_cloud.pcd')
features_path = os.path.join(pred_dir, 'clip_features.npy')

import open3d as o3d
import numpy as np
# Load point cloud
pcd = o3d.io.read_point_cloud(pcd_path)
# Load features
features = np.load(features_path)
# Convert point cloud to numpy array
pcd_points = np.asarray(pcd.points)
# Convert features to numpy array
features = np.asarray(features)
# Print the shapes of the loaded data
print(f'pcd shape: {pcd_points.shape}')
print(f'features shape: {features.shape}')

# print(f'pcd: {pcd}')
# print(f'features: {features}')

import json

segments_anno_path = os.path.join(pred_dir, 'segments_anno.json')
with open(segments_anno_path, 'r') as f:
    segments_anno = json.load(f)
print(f'segments_anno: {segments_anno}')


obj_pcds = []
for i, seg in enumerate(segments_anno["segGroups"]):
    obj = pcd.select_by_index(seg["segments"])
    obj_pcds.append(obj)

print(f"Number of objects: {len(obj_pcds)}")


# extract pointwise embeddings
pointwise_embeddings = np.zeros((len(pcd_points), features.shape[1]))
for i, seg in enumerate(segments_anno["segGroups"]):
    obj = pcd.select_by_index(seg["segments"])
    obj_points = np.asarray(obj.points)
    obj_indices = np.where(np.all(pcd_points == obj_points, axis=1))[0]
    pointwise_embeddings[obj_indices] = features[i]
# Save pointwise embeddings to a file


pred_features = pointwise_embeddings

# %%
gt_dir_path = '/scratch2/public_scratch/toponav/indoor-topo-loc/exps/swayam/replica_semantic_root/office_0/Sequence_1/saved-maps-gt/pointclouds'

import h5py

gt_pcd_path = os.path.join(gt_dir_path, 'pc_points.h5')
gt_features_path = os.path.join(gt_dir_path, 'pc_features.h5')
gt_embeddings_path = os.path.join(gt_dir_path, 'pc_embeddings.h5')
gt_confidences_path = os.path.join(gt_dir_path, 'pc_confidences.h5')
gt_colors_path = os.path.join(gt_dir_path, 'pc_colors.h5')

# Load point cloud
with h5py.File(gt_pcd_path, 'r') as f:
    gt_pcd = f['pc_points'][:]
# Load features
with h5py.File(gt_features_path, 'r') as f:
    gt_features = f['pc_features'][:]
# Load embeddings
with h5py.File(gt_embeddings_path, 'r') as f:
    gt_embeddings = f['pc_embeddings'][:]
# Load confidences
with h5py.File(gt_confidences_path, 'r') as f:
    gt_confidences = f['pc_confidences'][:]
# Load colors
with h5py.File(gt_colors_path, 'r') as f:
    gt_colors = f['pc_colors'][:]

print(f'gt_pcd shape: {gt_pcd.shape}')
print(f'gt_features shape: {gt_features.shape}')
print(f'gt_embeddings shape: {gt_embeddings.shape}')
print(f'gt_confidences shape: {gt_confidences.shape}')
print(f'gt_colors shape: {gt_colors.shape}')

# %%
pred_embeddings = pred_features
gt_embeddings = gt_embeddings


