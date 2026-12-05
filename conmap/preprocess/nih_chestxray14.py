"""
Preprocess NIH ChestX-ray14 into multi-label classification CSVs.

Uses the official NIH train_val / test image lists, then splits train_val into
train/valid at the patient level. Finding Labels (pipe-separated) are converted
to a 14-dim multi-hot vector. "No Finding" maps to all zeros.
"""

import os
import tarfile
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from conmap.constants import *

np.random.seed(0)


def extract_nih_images(img_dir=NIH_IMG_DIR, force=False):
    """Extract images_*.tar.gz under NIH_IMG_DIR into that directory."""
    img_dir = Path(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    sample = next(img_dir.rglob("*.png"), None)
    if sample is not None and not force:
        print(f"Found existing PNG under {img_dir} (e.g. {sample}), skip extract.")
        return

    archives = sorted(img_dir.glob("images_*.tar.gz"))
    if not archives:
        raise FileNotFoundError(
            f"No images_*.tar.gz found under {img_dir}. "
            "Download NIH ChestX-ray14 image archives first."
        )

    for archive in tqdm(archives, desc="Extract NIH tarballs"):
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(path=img_dir)
        print(f"Extracted {archive.name}")


def build_image_index(img_dir=NIH_IMG_DIR):
    """Map basename -> absolute path for all PNGs under img_dir."""
    img_dir = Path(img_dir)
    index = {}
    for path in img_dir.rglob("*.png"):
        index[path.name] = str(path.resolve())
    return index


def multi_hot_labels(finding_labels, class_names=NIH_CLASS_NAMES):
    labels = np.zeros(len(class_names), dtype=np.float32)
    if pd.isna(finding_labels):
        return labels
    names = [n.strip() for n in str(finding_labels).split("|") if n.strip()]
    # NIH uses "Pleural_Thickening" with underscore in some dumps, space in others
    name_map = {c: i for i, c in enumerate(class_names)}
    name_map["Pleural Thickening"] = name_map["Pleural_Thickening"]
    for name in names:
        if name == "No Finding":
            continue
        if name in name_map:
            labels[name_map[name]] = 1.0
    return labels


def preprocess_nih_chestxray14(
    seed=0,
    valid_pct=NIH_VALID_PCT,
    extract=False,
    require_images=True,
):
    if not NIH_DATA_ENTRY_CSV.exists():
        raise FileNotFoundError(
            f"Please make sure NIH ChestX-ray14 is stored at {NIH_DATA_DIR}"
        )

    if extract:
        extract_nih_images(NIH_IMG_DIR)

    df = pd.read_csv(NIH_DATA_ENTRY_CSV)
    # normalize column names that may contain brackets
    df = df.rename(
        columns={
            "OriginalImage[Width": "OriginalImageWidth",
            "Height]": "OriginalImageHeight",
            "OriginalImagePixelSpacing[x": "PixelSpacingX",
            "y]": "PixelSpacingY",
        }
    )

    label_mat = np.stack(
        [multi_hot_labels(x) for x in df["Finding Labels"]], axis=0
    )
    for i, name in enumerate(NIH_CLASS_NAMES):
        df[name] = label_mat[:, i]

    img_index = build_image_index(NIH_IMG_DIR)
    if require_images and len(img_index) == 0:
        raise FileNotFoundError(
            f"No PNG images found under {NIH_IMG_DIR}. "
            "Re-run with --extract after downloading image archives."
        )

    def resolve_path(image_index):
        if image_index in img_index:
            return img_index[image_index]
        # NIH tarballs extract to <NIH_IMG_DIR>/images/*.png
        nested = NIH_IMG_DIR / "images" / image_index
        if nested.exists():
            return str(nested.resolve())
        flat = NIH_IMG_DIR / image_index
        if flat.exists():
            return str(flat.resolve())
        return str(nested)

    df["Path"] = df["Image Index"].apply(resolve_path)
    if require_images:
        exists_mask = df["Path"].apply(lambda p: os.path.exists(p))
        missing = (~exists_mask).sum()
        if missing:
            print(
                f"Warning: {missing}/{len(df)} images missing on disk; "
                "keeping rows with Path for later extraction."
            )

    with open(NIH_TRAIN_VAL_LIST) as f:
        train_val_ids = set(line.strip() for line in f if line.strip())
    with open(NIH_TEST_LIST) as f:
        test_ids = set(line.strip() for line in f if line.strip())

    train_val_df = df[df["Image Index"].isin(train_val_ids)].copy()
    test_df = df[df["Image Index"].isin(test_ids)].copy()

    # patient-level split of official train_val into train / valid
    gss = GroupShuffleSplit(n_splits=1, test_size=valid_pct, random_state=seed)
    groups = train_val_df["Patient ID"].values
    train_idx, valid_idx = next(gss.split(train_val_df, groups=groups))
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    valid_df = train_val_df.iloc[valid_idx].reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    keep_cols = (
        ["Image Index", "Path", "Patient ID", "Patient Age", "Patient Sex",
         "View Position", "Finding Labels"]
        + list(NIH_CLASS_NAMES)
    )
    # keep only columns that exist
    keep_cols = [c for c in keep_cols if c in train_df.columns]
    train_df = train_df[keep_cols]
    valid_df = valid_df[keep_cols]
    test_df = test_df[keep_cols]

    print(f"Number of train samples: {len(train_df)}")
    print(f"Number of valid samples: {len(valid_df)}")
    print(f"Number of test samples: {len(test_df)}")
    print("Train label counts:")
    print(train_df[NIH_CLASS_NAMES].sum().astype(int).to_string())

    for path, frame in [
        (NIH_TRAIN_CSV, train_df),
        (NIH_VALID_CSV, valid_df),
        (NIH_TEST_CSV, test_df),
    ]:
        if path.exists():
            os.remove(path)
        frame.to_csv(path, index=False)
        print(f"Wrote {path}")


if __name__ == "__main__":
    parser = ArgumentParser("NIH ChestX-ray14 classification dataset maker")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--valid_pct", type=float, default=NIH_VALID_PCT)
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract images_*.tar.gz under NIH_IMG_DIR before building CSVs",
    )
    parser.add_argument(
        "--allow_missing_images",
        action="store_true",
        help="Build CSVs even if PNG files are not yet extracted",
    )
    args = parser.parse_args()
    preprocess_nih_chestxray14(
        seed=args.seed,
        valid_pct=args.valid_pct,
        extract=args.extract,
        require_images=not args.allow_missing_images,
    )
