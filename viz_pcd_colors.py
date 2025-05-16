import open3d as o3d
import json
import numpy as np
import random


# Function to load point cloud and segment annotation data
def load_pcd_and_segments(pcd_path, segments_anno_path):
    # Load point cloud
    pcd = o3d.io.read_point_cloud(pcd_path)
    # Load segment annotations
    with open(segments_anno_path, "r") as f:
        segments_anno = json.load(f)

    return pcd, segments_anno


# Function to assign colors to point cloud based on objectId
def assign_colors(pcd, segments_anno):
    # Create a dictionary to store unique colors for each objectId
    object_colors = {}

    # Random color generator for each objectId
    def generate_random_color():
        return [random.random() for _ in range(3)]

    # Get the points from the point cloud
    points = np.asarray(pcd.points)

    # Create a color array for the points
    colors = np.zeros((points.shape[0], 3))

    # Iterate through the segGroups in the annotation file
    for seg_group in segments_anno.get("segGroups", []):
        object_id = seg_group.get("objectId")
        segments = seg_group.get("segments", [])

        # Assign a new random color to the objectId if it doesn't exist yet
        if object_id not in object_colors:
            object_colors[object_id] = generate_random_color()

        # Get the color for this objectId
        color = object_colors[object_id]

        # Assign color to the points in this segment
        for seg_id in segments:
            if seg_id < len(points):
                colors[seg_id] = color

    # Set the new colors to the point cloud
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


# Function to save the new colored point cloud
def save_colored_pcd(pcd, output_path):
    o3d.io.write_point_cloud(output_path, pcd)


# Main execution
def main(pcd_path, segments_anno_path, output_pcd_path):
    # Load the point cloud and segment annotations
    pcd, segments_anno = load_pcd_and_segments(pcd_path, segments_anno_path)

    # Assign colors based on objectId
    colored_pcd = assign_colors(pcd, segments_anno)

    # Save the new colored point cloud
    save_colored_pcd(colored_pcd, output_pcd_path)
    print(f"Colored point cloud saved to: {output_pcd_path}")


# Example usage
# exp_name = "replica_low_room0_cg-detector_2025-05-06-12-57-39.353768"
exp_name = "latest_map"
run_name = "stride_50_ours_office3_sweep_run_outputs"
segments_anno_path = f"/scratch2/public_scratch/toponav/indoor-topo-loc/exps/swayam/{run_name}/{exp_name}/segments_anno.json"
pcd_path = f"/scratch2/public_scratch/toponav/indoor-topo-loc/exps/swayam/{run_name}/{exp_name}/point_cloud.pcd"

output_pcd_path = f"/scratch2/public_scratch/toponav/indoor-topo-loc/exps/swayam/{run_name}/{exp_name}/colored_pcd.pcd"

main(pcd_path, segments_anno_path, output_pcd_path)