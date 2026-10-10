"""Class-agnostic segmentation (FastSAM) and open-vocabulary embeddings (CLIP)."""

from pathlib import Path

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image
from ultralytics import FastSAM

DEVICE = "mps"
MODELS = Path(__file__).parents[2] / "data" / "models"


def padded_box(mask: np.ndarray, padding: float) -> tuple[slice, slice]:
    """Index for the mask's bounding box, grown on each side by a fraction of its size."""
    v, u = np.nonzero(mask)
    pad_v, pad_u = int(np.ptp(v) * padding), int(np.ptp(u) * padding)
    return slice(max(v.min() - pad_v, 0), v.max() + pad_v + 1), slice(
        max(u.min() - pad_u, 0), u.max() + pad_u + 1
    )


class Perception:
    def __init__(self) -> None:
        self.segmenter = FastSAM(MODELS / "FastSAM-s.pt")
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-16", pretrained="laion2b_s34b_b88k", device=DEVICE, cache_dir=MODELS
        )
        self.clip.eval()
        self.tokenizer = open_clip.get_tokenizer("ViT-B-16")

    def segment(self, bgr: np.ndarray) -> np.ndarray:
        """(M, H, W) bool masks."""
        result = self.segmenter(
            bgr, device=DEVICE, retina_masks=True, imgsz=1024, conf=0.4, iou=0.9, verbose=False
        )[0]
        assert result.masks is not None, "no masks found"
        return result.masks.data.cpu().numpy().astype(bool)

    @torch.no_grad()
    def embed_images(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        """(M, D) unit-norm CLIP embeddings."""
        batch = [
            self.preprocess(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            for image in images_bgr
        ]
        features = self.clip.encode_image(torch.stack(batch).to(DEVICE))
        return torch.nn.functional.normalize(features, dim=1).cpu().numpy()

    @torch.no_grad()
    def embed_text(self, text: str) -> np.ndarray:
        """(D,) unit-norm CLIP embedding."""
        features = self.clip.encode_text(self.tokenizer([text]).to(DEVICE))
        return torch.nn.functional.normalize(features, dim=1)[0].cpu().numpy()
