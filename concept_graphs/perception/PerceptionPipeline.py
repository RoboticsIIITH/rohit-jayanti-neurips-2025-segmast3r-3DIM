import os
from typing import Dict, List, Union
import torch
import numpy as np
from pathlib import Path
import copy
from .ft_extraction.SegFeatureExtractor import SegFeatureExtractor
from .segmentation.SegmentationModel import SegmentationModel
from .rgbd_to_pcd import rgbd_to_object_pcd
from .segmentation.utils import (
    extract_rgb_crops,
    extract_mask_crops,
    safe_bbox_inflate,
    mask_subtract_contained,
)


def filter_list(list: List, mask: List[bool]):
    return [o for (o, m) in zip(list, mask) if m]


class PerceptionPipeline:
    def __init__(
        self,
        segmentation_model: SegmentationModel,
        segment_scoring_method: str,
        ft_extractor: SegFeatureExtractor,
        inflate_bbox_px: int,
        depth_trunc: float,
        mask_subtract_contained: bool,
        semantic_similarity: "SemanticSimilarity" = None,
        bg_classes: Union[List[str], None] = None,
        bg_sim_thresh: float = 1.0,
        crop_bg_color: Union[int, None] = None,
        min_mask_area_px: int = 50,
        min_points_pcd: int = 50,
        debug_images: bool = False,
        debug_dir: str = ".",
    ):
        self.segmentation_model = segmentation_model
        self.segment_scoring_method = segment_scoring_method
        self.ft_extractor = ft_extractor
        self.depth_trunc = depth_trunc
        self.inflate_bbox_px = inflate_bbox_px
        self.crop_bg_color = crop_bg_color
        self.mask_subtract_contained = mask_subtract_contained
        self.semantic_similarity = semantic_similarity
        self.bg_classes = bg_classes
        self.bg_sim_thresh = bg_sim_thresh
        self.min_mask_area_px = min_mask_area_px
        self.min_points_pcd = min_points_pcd
        self.debug_images = debug_images
        self.debug_dir = Path(debug_dir)
        self.debug_counter = 0

        self.bg_features = None

        # Compute features for bg_class
        if self.bg_classes is not None:
            self.bg_features = self.ft_extractor.encode_text(self.bg_classes)
            self.bg_features.to(self.ft_extractor.device)

        if self.debug_images:
            os.makedirs(self.debug_dir / "segments", exist_ok=True)

    def __call__(
        self, rgb1: np.ndarray, depth1: np.ndarray, intrinsics1: np.ndarray,
                rgb2: np.ndarray, depth2: np.ndarray, intrinsics2: np.ndarray
    ) -> Dict[str, Union[np.ndarray, List[np.ndarray]]]:
        masks1, bbox1, conf1 = self.segmentation_model(rgb1)
        masks2, bbox2, conf2 = self.segmentation_model(rgb2)

        if masks1 is None or bbox1 is None or conf1 is None:
            return None
        
        if masks2 is None or bbox2 is None or conf2 is None:
            return None

        # Penalty if original bbox touches image border
        # h, w = rgb1.shape[:2]
        # touches_left1 = bbox1[:, 0] <= 0
        # touches_right1 = bbox1[:, 2] >= w - 1
        # touches_top1 = bbox1[:, 1] <= 0
        # touches_bottom1 = bbox1[:, 3] >= h - 1
        # touches_border1 = touches_left1 | touches_right1 | touches_top1 | touches_bottom1
        # touches_border1 = touches_border1.cpu().numpy()

        # h, w = rgb2.shape[:2]
        # touches_left2 = bbox2[:, 0] <= 0
        # touches_right2 = bbox2[:, 2] >= w - 1
        # touches_top2 = bbox2[:, 1] <= 0
        # touches_bottom2 = bbox2[:, 3] >= h - 1
        # touches_border2 = touches_left2 | touches_right2 | touches_top2 | touches_bottom2
        # touches_border2 = touches_border2.cpu().numpy()

        # if self.inflate_bbox_px > 0:
        #     bbox1 = safe_bbox_inflate(
        #         bbox1, self.inflate_bbox_px, rgb1.shape[1], rgb1.shape[0]
        #     )
        #     bbox2 = safe_bbox_inflate(
        #         bbox2, self.inflate_bbox_px, rgb2.shape[1], rgb2.shape[0]
        #     )

        # if self.mask_subtract_contained:
        #     masks1 = mask_subtract_contained(bbox1, masks1)
        #     masks2 = mask_subtract_contained(bbox2, masks2)

        # masks1, bbox1, conf1 = (
        #     masks1.cpu().numpy(),
        #     bbox1.cpu().numpy(),
        #     conf1.cpu().numpy(),
        # )

        # masks2, bbox2, conf2 = (
        #     masks2.cpu().numpy(),
        #     bbox2.cpu().numpy(),
        #     conf2.cpu().numpy(),
        # )

        masks1, conf1 = (
            masks1.cpu().numpy(),
            conf1.cpu().numpy(),
        )

        masks2, conf2 = (
            masks2.cpu().numpy(),
            conf2.cpu().numpy(),
        )

        areas1 = masks1.sum(axis=-1).sum(axis=-1)
        areas2 = masks2.sum(axis=-1).sum(axis=-1)

        # Choose scoring method
        if self.segment_scoring_method == "confidence":
            scores1 = conf1
            scores2 = conf2
        elif self.segment_scoring_method == "area":
            scores1 = areas1
            scores2 = areas2
        else:
            raise ValueError(
                f"Invalid segment scoring method: {self.segment_scoring_method}"
            )

        # # Penalty for touching border
        # if touches_border1.any():
        #     scores1[touches_border1] = scores1[touches_border1] * 0.10
        # if touches_border2.any():
        #     scores2[touches_border2] = scores2[touches_border2] * 0.10

        # Segment filtering
        keep1 = areas1 > self.min_mask_area_px
        keep2 = areas2 > self.min_mask_area_px
        masks1, bbox1, scores1 = masks1[keep1], bbox1[keep1], scores1[keep1]
        masks2, bbox2, scores2 = masks2[keep2], bbox2[keep2], scores2[keep2]
        
        # masks1, scores1 = masks1[keep1], scores1[keep1]
        # masks2, scores2 = masks2[keep2], scores2[keep2]

        mask_crops2 = extract_mask_crops(masks2, bbox2)
        rgb_crops2 = extract_rgb_crops(rgb2, bbox2, mask_crops2)

        match_results, features1, features2 = self.ft_extractor(
            rgb1,
            rgb2,
            masks1,
            masks2
        )

        print(f"Self.bg_features: {self.bg_features}")
        print(f"Self.bg_classes: {self.bg_classes}")

        if self.bg_features is not None:
            raise NotImplementedError(
                "Background features are not implemented yet."
            )
        else:
            print("\n\n\n")
            print(f"BG Features: {self.bg_features}")
            print('\n\n\n')

        features1 = features1.cpu().numpy()
        features2 = features2.cpu().numpy()
        features1 = features1.squeeze(0).T
        features2 = features2.squeeze(0).T

        pcd_points2, pcd_rgb2 = rgbd_to_object_pcd(
            rgb2, depth2, masks2, intrinsics2, depth_trunc=self.depth_trunc
        )

        print(f"Shape of pcd_points2: {len(pcd_points2)}")
        print(f"Shape of pcd_rgb2: {len(pcd_rgb2)}")
        print(f"Shape of rgb_crops2: {len(rgb_crops2)}")
        print(f"Shape of mask_crops2: {len(mask_crops2)}")
        print(f"Shape of features2: {features2.shape}")

        if self.debug_images:
            from concept_graphs.viz.segmentation import plot_segments
            import matplotlib.pyplot as plt

            img_name = str(self.debug_counter).zfill(7) + ".png"
            plot_segments(rgb1, torch.from_numpy(masks2))
            plt.savefig(self.debug_dir / "segments" / img_name)
            plt.close()
            self.debug_counter += 1

        # Filter empty point clouds. They can happen at this stage because of depth truncation
        mask = [len(p) > self.min_points_pcd for p in pcd_points2]
        print(f"Shape of mask: {(np.array(mask).shape)}")

        result = dict(
            rgb_crops=filter_list(rgb_crops2, mask),
            mask_crops=filter_list(mask_crops2, mask),
            features=features2[mask],
            pcd_points=filter_list(pcd_points2, mask),
            pcd_rgb=filter_list(pcd_rgb2, mask),
            scores=scores2[mask],
            # is_bg=bg[mask],
            # TODO: add bg mask
            is_bg=[False] * len(mask),
        )

        # TEMP FIX. This seems to help with memory.
        result = copy.deepcopy(result)
        return result
