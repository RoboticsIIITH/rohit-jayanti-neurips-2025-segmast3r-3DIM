import torch
from PIL import Image
from PIL.ImageOps import exif_transpose
import torchvision.transforms as T
from torchvision.transforms import functional as TF
from pathlib import Path

import sys
sys.path.append("concept_graphs/perception/ft_extraction/mast3r-seg-inference/")
from model_infer import MASt3RSegFeatInfer
from configs.default import cfg

ImgNorm = T.Compose([T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

def resize_longest_side(pil_img, target=512):
    w, h = pil_img.size
    scale = target / max(w, h)
    new_size = (int(w * scale), int(h * scale))

    if new_size[0] % 16 != 0 or new_size[1] % 16 != 0:
        if new_size[0] % 16 != 0:
            possibility_1 = (new_size[0] // 16) * 16
            possibility_2 = (new_size[0] // 16 + 1) * 16
            if abs(possibility_1 - new_size[0]) < abs(possibility_2 - new_size[0]):
                new_size = (possibility_1, new_size[1])
            else:
                new_size = (possibility_2, new_size[1])
        if new_size[1] % 16 != 0:
            possibility_1 = (new_size[1] // 16) * 16
            possibility_2 = (new_size[1] // 16 + 1) * 16
            if abs(possibility_1 - new_size[1]) < abs(possibility_2 - new_size[1]):
                new_size = (new_size[0], possibility_1)
            else:
                new_size = (new_size[0], possibility_2)

    if new_size[0] % 16 != 0 or new_size[1] % 16 != 0:
        raise ValueError("Kill yourself at this point")

    return pil_img.resize(new_size, Image.BILINEAR)


def resize_masks(masks: torch.Tensor, size: tuple) -> torch.Tensor:
    """Resize all masks (M, H, W) to (M, H_new, W_new) using nearest neighbor"""
    return torch.stack(
        [
            TF.resize(
                mask.unsqueeze(0), size, interpolation=TF.InterpolationMode.NEAREST
            ).squeeze(0)
            for mask in masks
        ]
    )

class SegFeatureExtractor:
    def __init__(self):
        ckpt_path = Path("/scratch/public_scratch/toponav/indoor-topo-loc/exps/mast3rseg-exps/spp_resz176_2025-03-03_15-43-39/last.ckpt")
        self.target = 512

        self.cfg_path = Path("/scratch/public_scratch/toponav/indoor-topo-loc/exps/mast3rseg-exps/spp_resz176_2025-03-03_15-43-39/config.yaml")
        cfg.merge_from_file(self.cfg_path)
        self.model = MASt3RSegFeatInfer(cfg)

        self.model.load_state_dict(torch.load(ckpt_path, weights_only=False)["state_dict"], strict=False)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.prepare(self.device)

    def _preprocess(self, img1, img2, masks1, masks2):
        if not isinstance(img1, Image.Image):
            img1 = Image.fromarray(img1).convert("RGB")
            img2 = Image.fromarray(img2).convert("RGB")

        if not isinstance(masks1, torch.Tensor):
            masks1 = torch.from_numpy(masks1).to(torch.bool)
            masks2 = torch.from_numpy(masks2).to(torch.bool)

        img1 = exif_transpose(img1)
        img2 = exif_transpose(img2)

        img1 = resize_longest_side(img1, target=self.target)
        img2 = resize_longest_side(img2, target=self.target)

        img1 = ImgNorm(img1).unsqueeze(0).to(self.device)
        img2 = ImgNorm(img2).unsqueeze(0).to(self.device)

        _, _, H, W = img1.shape
        masks1 = resize_masks(masks1, (H, W)).unsqueeze(0).to(self.device)
        masks2 = resize_masks(masks2, (H, W)).unsqueeze(0).to(self.device)

        return img1, img2, masks1, masks2


    def __call__(self, img1, img2, masks1, masks2):
        img1, img2, masks1, masks2 = self._preprocess(img1, img2, masks1, masks2)
        with torch.no_grad():
            match_result, agg_desc0, agg_desc1 = self.model.infer_pair(
                img0=img1,
                img1=img2,
                masks0=masks1,
                masks1=masks2
            )
        return match_result, agg_desc0, agg_desc1
    