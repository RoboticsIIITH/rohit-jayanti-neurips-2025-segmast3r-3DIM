# Copied from mmdet3d/evaluation/functional/instance_seg_eval.py
# We fix instance seg metric to accept boolean instance seg mask of
# shape (n_points, n_instances) instead of integer mask of shape
# (n_points, ).
import numpy as np
import torch
import json
from mmengine.logging import print_log
from terminaltables import AsciiTable
import pdb
from scannet_utils.evaluate_semantic_instance import scannet_eval
# from mmdet3d.evaluation.functional.instance_seg_eval import scannet_eval
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree     # fast CPU KDTree
import argparse
from pathlib import Path


# 1) We fix this line: info[file_name]['mask'] = mask[i].
# 2) mask.max() + 1 in for is always equal to 2.
#    We have changed it to mask.shape[0] for iterating over all masks.
def aggregate_predictions(masks, labels, scores, valid_class_ids):
    """Maps predictions to ScanNet evaluator format.

    Args:
        masks (list[torch.Tensor]): Per scene predicted instance masks.
        labels (list[torch.Tensor]): Per scene predicted instance labels.
        scores (list[torch.Tensor]): Per scene predicted instance scores.
        valid_class_ids (tuple[int]): Ids of valid categories.

    Returns:
        list[dict]: Per scene aggregated predictions.
    """
    infos = []
    for id, (mask, label, score) in enumerate(zip(masks, labels, scores)):
        mask = mask.clone().numpy()
        label = label.clone().numpy()
        score = score.clone().numpy()
        info = dict()
        for i in range(mask.shape[0]):
            # match pred_instance['filename'] from assign_instances_for_scan
            file_name = f'{id}_{i}'
            info[file_name] = dict()
            info[file_name]['mask'] = mask[i]
            info[file_name]['label_id'] = 3
            info[file_name]['conf'] = 1.0
        infos.append(info)
    return infos


# For some reason the inputs are not torch.Tensor but np.ndarray.
# We just remove torch -> numpy conversion here.
def rename_gt(gt_semantic_masks, gt_instance_masks, valid_class_ids):
    """Maps gt instance and semantic masks to instance masks for ScanNet
    evaluator.

    Args:
        gt_semantic_masks (list[np.ndarray]): Per scene gt semantic masks.
        gt_instance_masks (list[np.ndarray]): Per scene gt instance masks.
        valid_class_ids (tuple[int]): Ids of valid categories.

    Returns:
        list[np.array]: Per scene instance masks.
    """
    renamed_instance_masks = []
    for semantic_mask, instance_mask in zip(gt_semantic_masks,
                                            gt_instance_masks):
        unique = np.unique(instance_mask)
        assert len(unique) < 1000
        for i in unique:
            semantic_instance = semantic_mask[instance_mask == i]
            semantic_unique = np.unique(semantic_instance)
            assert len(semantic_unique) == 1
            if semantic_unique[0] in valid_class_ids:
                instance_mask[instance_mask ==
                              i] = 1000 * semantic_unique[0] + i
        renamed_instance_masks.append(instance_mask)
    return renamed_instance_masks



VALID_CLASS_IDS = np.asarray([3, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 26, 29, 34, 35, 37, 44, 47, 52, 54, 56, 59, 60, 61, 62, 63, 64, 65, 70, 71, 76, 78, 79, 80, 82, 83, 87, 88, 91, 92, 95, 97, 98])


def read_replica_gt(gt_file_path):
    """Read Replica ground truth file and convert to ScanNet evaluator format.

    Args:
        gt_file_path (str): Path to the ground truth file (e.g., 'office0.txt')

    Returns:
        np.ndarray: Instance mask in ScanNet format.
    """
    # Read the ground truth file
    with open(gt_file_path, 'r') as f:
        lines = f.readlines()

    instance_mask = []
    for line in lines:
        sem_instance_id = int(line) # combined semantic + instance id
        if sem_instance_id != 0 and sem_instance_id != 255:
            instance_id = sem_instance_id % 1000
            class_id = sem_instance_id // 1000
            if class_id not in VALID_CLASS_IDS:
                instance_mask.append(0)
                continue
            new_sem_instance_id = ((3 * 1000) + instance_id)
            instance_mask.append(new_sem_instance_id)
        else:
            instance_mask.append(0)
    
    instance_mask = torch.tensor(instance_mask)
    return [instance_mask]


def read_segments_anno(json_path):
    """Read segments_anno.json and create point_id to object_id mapping.
    
    Args:
        json_path (str): Path to segments_anno.json file
        
    Returns:
        np.ndarray: Array of shape (num_points,) where each element is the object_id 
                   for that point_id. Points not in any segment will have object_id 0.
    """
    # Read the JSON file
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Find the maximum point ID to determine array size
    max_point_id = 0 # number of points in the point-cloud
    for seg_group in data['segGroups']:
        if seg_group['segments']:
            max_point_id = max(max_point_id, max(seg_group['segments']))
    
    num_objects = len(data['segGroups']) # number of objects/instance in the scene
    
    # Initialize array with zeros (0 means no object)
    object_to_point = torch.zeros((num_objects, max_point_id + 1))
    object_to_class_id = 3 * torch.ones(num_objects)
    object_to_conf = torch.ones(num_objects)
    
    # Fill in the object IDs
    for seg_group in data['segGroups']:
        object_id = seg_group['objectId']
        for point_id in seg_group['segments']:
            object_to_point[object_id][point_id] = 1
    
    return [object_to_point], [object_to_class_id], [object_to_conf]


def read_segments_anno_nn(json_path: str,
                          pred_pcd_path: str,
                          gt_mesh_ply_path: str,
                          gt_label_path: str,
                          tau: float = 0.03):
    """
    Convert `segments_anno.json` + prediction point cloud into the *vertex‑aligned*
    mask format required by the ScanNet evaluator.

    Args
    ----
    json_path        : path to `segments_anno.json`
    pred_pcd_path    : path to `point_cloud.pcd` that the indices in json refer to
    gt_mesh_ply_path : path to `mesh.ply` (ScanNet / Replica GT mesh)
    gt_label_path    : same txt you already pass to `read_replica_gt`,
                       used only to know N_gt (faster than re‑parsing ply)
    tau              : [m] distance cut‑off; GT vertices farther than `tau`
                       from *any* pred point are left as background (id 0).

    Returns
    -------
    pred_instance_masks  : list[torch.Tensor]  –  (n_instances, N_gt)  {0,1}
    pred_instance_labels : list[torch.Tensor]  –  (n_instances,)       int
    pred_instance_scores : list[torch.Tensor]  –  (n_instances,)       float
    """
    import torch

    # a) prediction cloud  (N_pred × 3)
    pc_pred = o3d.io.read_point_cloud(pred_pcd_path)
    pred_xyz = np.asarray(pc_pred.points, dtype=np.float32)

    # b) GT mesh vertices  (N_gt × 3)
    mesh = trimesh.load(gt_mesh_ply_path, process=False)
    gt_xyz = mesh.vertices.astype(np.float32)
    N_gt = gt_xyz.shape[0]                      # ~ 9 M

    # c) gt labels length sanity check (faster than len(gt_xyz) on ply)
    with open(gt_label_path, "r") as f:
        assert len(f.readlines()) == N_gt, "mesh.ply and room0.txt disagree!"

    # d) parse segments_anno.json
    with open(json_path, "r") as f:
        data = json.load(f)

    max_point_idx = max(max(sg["segments"]) for sg in data["segGroups"])
    if max_point_idx >= pred_xyz.shape[0]:
        raise ValueError("segments_anno.json refers to non‑existent point ids")

    # point‑idx → object‑id  (0 = background)
    point2obj = np.zeros(pred_xyz.shape[0], dtype=np.int32)
    for sg in data["segGroups"]:
        obj_id = sg["objectId"] + 1            # +1 so background stays 0
        for pid in sg["segments"]:
            point2obj[pid] = obj_id
    n_objs = point2obj.max()

    # ------------------------------------------------------------------ 2. KDTree transfer
    kdt = cKDTree(pred_xyz)                    # O(N_pred log N_pred)

    dists, nn_idx = kdt.query(gt_xyz, k=1, distance_upper_bound=tau)
    #
    # nn_idx[i] == pred_xyz.shape[0] means "no neighbour within tau"
    #
    valid = nn_idx < pred_xyz.shape[0]
    gt2obj = np.zeros(N_gt, dtype=np.int32)    # default background
    gt2obj[valid] = point2obj[nn_idx[valid]]

    # ------------------------------------------------------------------ 3. build boolean masks (n_objs × N_gt)
    masks = np.zeros((n_objs, N_gt), dtype=np.uint8)
    for obj in range(1, n_objs + 1):
        masks[obj - 1] = (gt2obj == obj).astype(np.uint8)

    # semantic label & confidence per instance
    labels = 3 * np.ones(n_objs, dtype=np.int16)       # cat‑agnostic "object"
    scores = np.ones(n_objs, dtype=np.float32)         # dummy 1.0

    # ------------------------------------------------------------------ 4. wrap as torch & lists (one scene)
    return [torch.from_numpy(masks)], \
           [torch.from_numpy(labels)], \
           [torch.from_numpy(scores)]


# No changes in this function. But it now calls updated aggregate_predictions
# and rename_gt.
def instance_cat_agnostic_eval(
                            # gt_semantic_masks,
                            #    gt_instance_masks,
                            gt_file_path,
                            pred_instance_masks,
                            pred_instance_labels,
                            pred_instance_scores,
                            valid_class_ids=(3,),
                            class_labels=['object'],
                            options=None,
                            logger=None
                        ):
    """Instance Segmentation Evaluation.

    Evaluate the result of the instance segmentation.

    Args:
        gt_semantic_masks (list[torch.Tensor]): Ground truth semantic masks.
        gt_instance_masks (list[torch.Tensor]): Ground truth instance masks.
        pred_instance_masks (list[torch.Tensor]): Predicted instance masks.
        pred_instance_labels (list[torch.Tensor]): Predicted instance labels.
        pred_instance_scores (list[torch.Tensor]): Predicted instance labels.
        valid_class_ids (tuple[int]): Ids of valid categories.
        class_labels (tuple[str]): Names of valid categories.ou
        options (dict, optional): Additional options. Keys may contain:
            `overlaps`, `min_region_sizes`, `distance_threshes`,
            `distance_confs`. Default: None.
        logger (logging.Logger | str, optional): The way to print the mAP
            summary. See `mmdet.utils.print_log()` for details. Default: None.

    Returns:
        dict[str, float]: Dict of results.
    """
    assert len(valid_class_ids) == len(class_labels)
    id_to_label = {
        valid_class_ids[i]: class_labels[i]
        for i in range(len(valid_class_ids))
    }
    preds = aggregate_predictions(
        masks=pred_instance_masks,
        labels=pred_instance_labels,
        scores=pred_instance_scores,
        valid_class_ids=valid_class_ids)
    # for mask in gt_semantic_masks:
    #     mask[mask > -1] = 3
    gts = read_replica_gt(gt_file_path)
    # gts = rename_gt(gt_semantic_masks, gt_instance_masks, valid_class_ids)
    metrics = scannet_eval(
        preds=preds,
        gts=gts,
        options=options,
        valid_class_ids=(3,),
        class_labels=['object'],
        id_to_label={3: 'object'})
    header = ['classes', 'AP_0.25', 'AP_0.50', 'AP']
    rows = []
    for label, data in metrics['classes'].items():
        aps = [data['ap25%'], data['ap50%'], data['ap']]
        rows.append([label] + [f'{ap:.4f}' for ap in aps])
    aps = metrics['all_ap_25%'], metrics['all_ap_50%'], metrics['all_ap']
    footer = ['Overall'] + [f'{ap:.4f}' for ap in aps]
    table = AsciiTable([header] + rows + [footer])
    table.inner_footing_row_border = True
    print_log('\n' + table.table, logger=logger)
    return metrics


def run_evaluation(map_dir: str, tau_value: float, gt_file_path: str, gt_mesh_ply_path: str, logger=None):
    """
    Runs instance segmentation evaluation for a given map and tau value.

    Args:
        map_dir (str): Path to the directory containing the map data (e.g., point_cloud.pcd, segments_anno.json).
        tau_value (float): Tau value for read_segments_anno_nn.
        gt_file_path (str): Path to the ground truth file (e.g., 'office0.txt').
        gt_mesh_ply_path (str): Path to the ground truth mesh PLY file.
        logger: Logger for scannet_eval.

    Returns:
        dict: A dictionary containing AP, AP25, and AP50 metrics.
    """
    map_dir_path = Path(map_dir)
    pred_pcd_path = map_dir_path / "point_cloud.pcd"
    segments_path = map_dir_path / "segments_anno.json"
    
    # gt_label_path is typically the same as gt_file_path for this script
    gt_label_path = gt_file_path

    print_log(f"Evaluating map: {map_dir} with tau: {tau_value}", logger=logger)
    print_log(f"Using pred_pcd_path: {pred_pcd_path}", logger=logger)
    print_log(f"Using segments_path: {segments_path}", logger=logger)
    print_log(f"Using gt_file_path: {gt_file_path}", logger=logger)
    print_log(f"Using gt_mesh_ply_path: {gt_mesh_ply_path}", logger=logger)

    if not pred_pcd_path.exists():
        print_log(f"Error: Prediction PCD file not found at {pred_pcd_path}", logger=logger, level=logging.ERROR)
        return {"AP": 0.0, "AP25": 0.0, "AP50": 0.0, "error": "pred_pcd_path not found"}
    if not segments_path.exists():
        print_log(f"Error: Segments annotation file not found at {segments_path}", logger=logger, level=logging.ERROR)
        return {"AP": 0.0, "AP25": 0.0, "AP50": 0.0, "error": "segments_path not found"}
    if not Path(gt_file_path).exists():
        print_log(f"Error: GT file not found at {gt_file_path}", logger=logger, level=logging.ERROR)
        return {"AP": 0.0, "AP25": 0.0, "AP50": 0.0, "error": "gt_file_path not found"}
    if not Path(gt_mesh_ply_path).exists():
        print_log(f"Error: GT mesh file not found at {gt_mesh_ply_path}", logger=logger, level=logging.ERROR)
        return {"AP": 0.0, "AP25": 0.0, "AP50": 0.0, "error": "gt_mesh_ply_path not found"}

    print_log("Projecting predicted masks to ground truth mesh...", logger=logger)
    pred_instance_masks, pred_instance_labels, pred_instance_scores = (
        read_segments_anno_nn(
            str(segments_path), str(pred_pcd_path), gt_mesh_ply_path, gt_label_path, tau=tau_value
        )
    )
    print_log("Projection complete.", logger=logger)

    metrics_result = instance_cat_agnostic_eval(
        gt_file_path, pred_instance_masks, pred_instance_labels, pred_instance_scores, logger=logger
    )

    print_log(f"Metrics for tau={tau_value}: {metrics_result}", logger=logger)
    return {
        "AP": metrics_result["all_ap"],
        "AP25": metrics_result["all_ap_25%"],
        "AP50": metrics_result["all_ap_50%"],
    }



# def main():
#     exp_name = "latest_map"
#     segments_path = f"/scratch2/public_scratch/toponav/indoor-topo-loc/exps/swayam/cnodes_out_baseline/{exp_name}/segments_anno.json"
#     pred_pcd_path = f"/scratch2/public_scratch/toponav/indoor-topo-loc/exps/swayam/cnodes_out_baseline/{exp_name}/point_cloud.pcd"
    
#     gt_file_path = "./replica/ground_truth/room0.txt"
#     gt_mesh_ply_path = "/scratch2/public_scratch/toponav/indoor-topo-loc/datasets/replica-dataset/facebookresearch/Replica-Dataset/dataset/room_0/mesh.ply"
#     gt_label_path = gt_file_path

#     print(f"Projecting predicted masks to ground truth mesh...")
#     pred_instance_masks, pred_instance_labels, pred_instance_scores = read_segments_anno_nn(segments_path, pred_pcd_path, gt_mesh_ply_path, gt_label_path)

#     print(f"Projection complete.")
#     print(f"Pred instance masks shape: {pred_instance_masks[0].shape}")
#     print(f"Pred instance labels shape: {pred_instance_labels[0].shape}")
#     print(f"Pred instance scores shape: {pred_instance_scores[0].shape}")

#     # print(f"{pred_instance_masks.shape = }")
#     # print(f"{pred_instance_labels.shape = }")
#     # print(f"{pred_instance_scores.shape = }")

#     metrics = instance_cat_agnostic_eval(
#         gt_file_path,
#         pred_instance_masks,
#         pred_instance_labels,
#         pred_instance_scores        
#     )

#     print(metrics)


# if __name__ == '__main__':
#     main()



def main_cli():
    parser = argparse.ArgumentParser(description="Run Instance Segmentation Evaluation")
    parser.add_argument("--map_dir", type=str, required=True, help="Path to the directory containing the map data (e.g., point_cloud.pcd, segments_anno.json)")
    parser.add_argument("--tau", type=float, required=True, help="Tau value for read_segments_anno_nn")
    parser.add_argument("--gt_file", type=str, required=True, help="Path to the ground truth file (e.g., 'room0.txt')")
    parser.add_argument("--gt_mesh", type=str, required=True, help="Path to the ground truth mesh PLY file (e.g., 'mesh.ply')")
    
    args = parser.parse_args()

    # Example of setting up a logger if you want to use mmengine.print_log more extensively
    # from mmengine.logging import MMLogger
    # logger = MMLogger.get_instance('instance_seg_eval')
    logger = None # Using basic print for now for simplicity, or configure as needed

    metrics = run_evaluation(args.map_dir, args.tau, args.gt_file, args.gt_mesh, logger=logger)
    print("Evaluation Metrics:")
    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    # Old main function content is moved to main_cli and run_evaluation
    # The original main() function might have had specific hardcoded paths.
    # This new __main__ block uses argparse for command-line usage.
    main_cli()