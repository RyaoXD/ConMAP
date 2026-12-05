"""
CheXlocalize dataset for zero-shot pathology localization.

Preprocessing follows XBench / CLIP-style grounding eval:
  resize image and GT mask to a square ``imsize`` (default 224), then evaluate
  Pointing Game / IoU in that shared coordinate frame.
"""

import os

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from conmap.constants import *

np.random.seed(42)


class CheXlocalizeLocalizationDataset(Dataset):
    """
    Returns:
        img: transformed RGB tensor (imsize x imsize)
        mask: float tensor (imsize, imsize) in {0, 1}
        pathology: str
        meta: dict
    """

    def __init__(
        self,
        split="valid",
        transform=None,
        data_pct=1.0,
        imsize=224,
        positive_only=True,
        **kwargs,
    ):
        super().__init__()
        self.split = split
        self.transform = transform
        self.imsize = imsize

        if split in ("valid", "val"):
            csv_path = CHEXLOCALIZE_VALID_SAMPLES_CSV
            self.split = "valid"
        elif split == "test":
            csv_path = CHEXLOCALIZE_TEST_SAMPLES_CSV
        else:
            raise ValueError(
                f"CheXlocalize localization supports valid/test, got {split}"
            )

        if not os.path.exists(csv_path):
            raise RuntimeError(
                f"{csv_path} does not exist! "
                "Run: python -m conmap.preprocess.chexlocalize"
            )

        self.df = pd.read_csv(csv_path)
        if positive_only and "has_mask" in self.df.columns:
            self.df = self.df[self.df["has_mask"] == 1].reset_index(drop=True)

        if data_pct != 1.0 and self.split == "valid":
            self.df = self.df.sample(frac=data_pct, random_state=42).reset_index(
                drop=True
            )

        if len(self.df) == 0:
            raise RuntimeError(
                f"No CheXlocalize samples for split={self.split}. "
                "Validation images must be available under CheXpert valid/."
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        img_path = row["Path"]
        mask_path = row["mask_path"]
        pathology = row["pathology"]

        # XBench-style: stretch both image and mask to the same square grid
        img = cv2.imread(str(img_path), 0)
        if img is None:
            raise FileNotFoundError(img_path)
        img = cv2.resize(img, (self.imsize, self.imsize), interpolation=cv2.INTER_AREA)
        img = Image.fromarray(img).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mask_path)
        mask = (mask > 127).astype(np.uint8)
        mask = cv2.resize(
            mask, (self.imsize, self.imsize), interpolation=cv2.INTER_NEAREST
        )
        mask = torch.from_numpy(mask.astype(np.float32))

        meta = {
            "img_id": row["img_id"],
            "pathology": pathology,
            "path": img_path,
            "orig_h": int(row.get("height", self.imsize)),
            "orig_w": int(row.get("width", self.imsize)),
        }
        return img, mask, pathology, meta


def chexlocalize_collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    masks = torch.stack([b[1] for b in batch], dim=0)
    pathologies = [b[2] for b in batch]
    metas = [b[3] for b in batch]
    return imgs, masks, pathologies, metas
