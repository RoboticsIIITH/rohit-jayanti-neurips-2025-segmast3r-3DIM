from typing import Tuple, List
import torch
from .sinkhorn import SinkhornSemanticSimilarity

class GeometricSimilarity:
    def __call__(
        self,
        main_pcd: torch.Tensor,
        main_centroid: torch.Tensor,
        other_pcd: torch.Tensor,
        other_centroid: torch.Tensor,
        symmetrical: bool,
    ) -> torch.Tensor:
        raise NotImplementedError


class SemanticSimilarity:
    def __call__(
        self, main_semantic: torch.Tensor, other_semantic: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError


class Similarity:

    def __init__(
        self,
        geometric_similarity: GeometricSimilarity,
        semantic_similarity: SemanticSimilarity,
        semantic_sim_thresh: float,
        geometric_sim_thresh: float,
    ):
        self.geometric_similarity = geometric_similarity
        self.semantic_similarity = semantic_similarity
        self.semantic_sim_thresh = semantic_sim_thresh
        self.geometric_sim_thresh = geometric_sim_thresh

    def __call__(
        self,
        main_semantic: torch.Tensor,
        main_pcd: List[torch.Tensor],
        main_centroid: torch.Tensor,
        other_semantic: torch.Tensor,
        other_pcd: List[torch.Tensor],
        other_centroid: torch.Tensor,
        mask_diagonal: bool,
    ) -> Tuple[List[bool], List[int]]:
        geometric_sim = self.geometric_similarity(
            main_pcd, main_centroid, other_pcd, other_centroid, mask_diagonal
        )
        semantic_sim = self.semantic_similarity(main_semantic, other_semantic)

        if mask_diagonal:
            semantic_sim.fill_diagonal_(-1)
            geometric_sim.fill_diagonal_(-1)

        mergeable = (geometric_sim > self.geometric_sim_thresh) & (
            semantic_sim > self.semantic_sim_thresh
        )

        semantic_sim_masked = torch.where(
            mergeable, semantic_sim, -torch.ones_like(semantic_sim)
        )

        merge = mergeable.any(dim=0).cpu().tolist()
        match_idx = semantic_sim_masked.argmax(dim=0).cpu().tolist()

        return merge, match_idx


class CombinedSimilarity:

    def __init__(
        self,
        geometric_similarity: GeometricSimilarity,
        semantic_similarity: SemanticSimilarity,
        semantic_sim_thresh: float,
        geometric_sim_thresh: float,
        sim_thresh: float,
        alpha: float = 0.5,
    ):
        self.geometric_similarity = geometric_similarity
        self.semantic_similarity = semantic_similarity
        self.semantic_sim_thresh = semantic_sim_thresh
        self.geometric_sim_thresh = geometric_sim_thresh
        self.sim_thresh = sim_thresh
        self.alpha = alpha

    def __call__(
        self,
        main_semantic: torch.Tensor,
        main_pcd: List[torch.Tensor],
        main_centroid: torch.Tensor,
        other_semantic: torch.Tensor,
        other_pcd: List[torch.Tensor],
        other_centroid: torch.Tensor,
        mask_diagonal: bool,
    ) -> Tuple[List[bool], List[int]]:
        geometric_sim = self.geometric_similarity(
            main_pcd, main_centroid, other_pcd, other_centroid, mask_diagonal
        )
        semantic_sim = self.semantic_similarity(main_semantic, other_semantic)

        if mask_diagonal:
            semantic_sim.fill_diagonal_(-1)
            geometric_sim.fill_diagonal_(-1)
        # print(f"Running with alpha={self.alpha}")
        combined = self.alpha * semantic_sim + (1 - self.alpha) * geometric_sim
        mergeable = (
            (geometric_sim > self.geometric_sim_thresh) &
            (semantic_sim > self.semantic_sim_thresh) &
            (combined > self.sim_thresh)
        )

        combined_masked = torch.where(mergeable, combined, -torch.ones_like(combined))

        merge = mergeable.any(dim=0).cpu().tolist()
        match_idx = combined_masked.argmax(dim=0).cpu().tolist()

        return merge, match_idx



class SimilarityOT:
    def __init__(self,
                 geom_sim: GeometricSimilarity,
                 sinkhorn_sim: SinkhornSemanticSimilarity,
                 geom_thresh: float,
                 ot_thresh:   float):
        self.geom_sim     = geom_sim
        self.sinkhorn_sim = sinkhorn_sim
        self.geom_thresh  = geom_thresh
        self.ot_thresh    = ot_thresh

    def __call__(self,
                 main_semantic: torch.Tensor,
                 main_pcd: List[torch.Tensor],
                 main_centroid: torch.Tensor,
                 other_semantic: torch.Tensor,
                 other_pcd: List[torch.Tensor],
                 other_centroid: torch.Tensor,
                 mask_diagonal: bool):
        
        # print(f"Running with geom_thresh={self.geom_thresh} and ot_thresh={self.ot_thresh}")

        geom = self.geom_sim(main_pcd, main_centroid,
                             other_pcd, other_centroid,
                             mask_diagonal)                       # (N1,N2)

        P = self.sinkhorn_sim(main_semantic, other_semantic)            # (N1 + 1, N2 + 1)

        N1 = P.shape[0] - 1
        N2 = P.shape[1] - 1

        if N1 == 0 or N2 == 0:
            return [False] * N2, [-1] * N2

        # --- 1. Geometric Filter ---
        geom_mask = geom > self.geom_thresh  # (N1, N2)

        # --- 2. Dustbin Filter ---
        other_argmax = P[:, :N2].argmax(dim=0) # Best match for other nodes (could be main node i or main dustbin N1)
        main_argmax = P[:N1, :].argmax(dim=1)  # Best match for main nodes (could be other node j or other dustbin N2)

        other_is_dustbinned = (other_argmax == N1)  # (N2) - True if j's best match is main dustbin
        main_is_dustbinned  = (main_argmax == N2)   # (N1) - True if i's best match is other dustbin

        # Create dustbin mask: mergeable only if NEITHER node maps best to a dustbin
        dustbin_mask = ~(main_is_dustbinned.unsqueeze(1) | other_is_dustbinned.unsqueeze(0)) # (N1, N2)

        # --- 3. Combine Geometric and Dustbin Filters ---
        preliminary_mask = geom_mask & dustbin_mask # (N1, N2)

        P_valid = P[:N1, :N2]

        if mask_diagonal:
            geom.fill_diagonal_(-1)
            P_valid.fill_diagonal_(0)
            geom_mask = geom > self.geom_thresh
            preliminary_mask = geom_mask & dustbin_mask

        # --- 4. OT Threshold Filter ---
        # Print P_valid to get an idea of how to set ot_thresh
        no_of_values_in_mask = (preliminary_mask == 1).sum()
        import pdb; pdb.set_trace()
        # Apply OT threshold to pairs that passed previous filters
        # mergeable = preliminary_mask & (P_valid > self.ot_thresh) # (N1, N2)
        mergeable = preliminary_mask
        no_of_values_in_mask_after_ot = (mergeable == 1).sum()

        # print(f"No. of values in mask after OT threshold: {no_of_values_in_mask_after_ot}")
        # print(f"No. of values in mask before OT threshold: {no_of_values_in_mask}")

        # --- 5. Final Output Calculation ---
        P_masked = torch.where(mergeable, P_valid, -torch.ones_like(P_valid))

        # Determine merge status for each 'other' node
        merge = mergeable.any(dim=0).cpu().tolist() # List[bool] (len N2)

        # Determine the best 'main' node index i for each 'other' node j
        match_idx = P_masked.argmax(dim=0).cpu().tolist() # List[int] (len N2)

        return merge, match_idx
