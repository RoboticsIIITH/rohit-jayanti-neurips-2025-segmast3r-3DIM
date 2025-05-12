# perception/similarity/sinkhorn.py
import torch
import torch.nn.functional as F
from .diff_feature_matcher import featureMatcher

class SinkhornSemanticSimilarity:
    def __init__(self):
        cfg = {}
        cfg["FEATURE_MATCHER"] = {}
        cfg["FEATURE_MATCHER"]["TYPE"] = "Sinkhorn"
        cfg["FEATURE_MATCHER"]["SINKHORN"] = {}
        cfg["FEATURE_MATCHER"]["SINKHORN"]["DUSTBIN_SCORE_INIT"] = 5.3937
        cfg["FEATURE_MATCHER"]["SINKHORN"]["NUM_IT"] = 50
        self.matcher = featureMatcher(cfg["FEATURE_MATCHER"])
        self.matcher.requires_grad_(False)
        self.matcher.to(torch.device("cuda"))


    @torch.no_grad()
    def __call__(self,
                 desc_a: torch.Tensor,   # (N1,D)
                 desc_b: torch.Tensor):  # (N2,D)

        if desc_a.numel() == 0 or desc_b.numel() == 0:
            return (torch.empty(0, 0, device=desc_a.device),
                    torch.empty(0, device=desc_a.device),
                    torch.empty(0, device=desc_a.device))

        desc_a = desc_a.t().unsqueeze(0)   # (1,D,N1)
        desc_b = desc_b.t().unsqueeze(0)   # (1,D,N2)

        logP = self.matcher(desc_a, desc_b)        # (1,N1+1,N2+1)
        P = torch.exp(logP[0])                     # drop batch dim
        return P
