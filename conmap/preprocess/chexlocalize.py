"""
Preprocess CheXlocalize for zero-shot pathology localization.

CheXlocalize provides radiologist pixel-level segmentations on CheXpert
validation/test CXRs for 10 pathologies. This script:
  1) extracts annotation/segmentation JSONs from CheXlocalize_files.zip
  2) resolves each study view to a CheXpert image path
  3) rasterizes polygon annotations into binary mask PNGs
  4) writes image-level CSVs and (image, pathology) sample CSVs for evaluation

Note: CheXpert's public release only includes the validation images used by
CheXlocalize val. Test rows are written when images are available.
"""

import json
import os
import shutil
import zipfile
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

from conmap.constants import *

np.random.seed(0)

_ZIP_JSON_NAMES = [
    "chexlocalize_tasks.json",
    "gt_annotations_val.json",
    "gt_annotations_test.json",
    "gt_segmentations_val.json",
    "gt_segmentations_test.json",
    "hb_annotations_test.json",
    "hb_salient_pt_test.json",
    "hb_segmentations_test.json",
    "gradcam_segmentations_val.json",
]


def extract_chexlocalize_jsons(force=False):
    CHEXLOCALIZE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    needed = [CHEXLOCALIZE_DATA_DIR / n for n in _ZIP_JSON_NAMES]
    if all(p.exists() for p in needed) and not force:
        print("CheXlocalize JSON files already present, skip extract.")
        return

    if not CHEXLOCALIZE_ZIP.exists():
        raise FileNotFoundError(
            f"Missing {CHEXLOCALIZE_ZIP}. Place CheXlocalize_files.zip there."
        )

    with zipfile.ZipFile(CHEXLOCALIZE_ZIP, "r") as zf:
        names = set(zf.namelist())
        for name in _ZIP_JSON_NAMES:
            if name not in names:
                print(f"Warning: {name} not found in zip, skip.")
                continue
            out = CHEXLOCALIZE_DATA_DIR / name
            with zf.open(name) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"Extracted {name}")


def img_id_to_chexpert_path(img_id):
    """
    Map CheXlocalize id 'patient64541_study1_view1_frontal'
    -> CheXpert-v1.0/{valid,test,train}/patient64541/study1/view1_frontal.jpg
    """
    parts = img_id.split("_")
    if len(parts) < 4:
        return None
    patient, study = parts[0], parts[1]
    view = "_".join(parts[2:]) + ".jpg"
    for split in ("valid", "test", "train"):
        path = CHEXPERT_DATA_DIR / split / patient / study / view
        if path.exists():
            return str(path.resolve())
    return None


def create_mask_from_polygons(polygons, img_dims):
    """Rasterize polygon list into a binary HxW mask (same as CheXlocalize repo)."""
    h, w = int(img_dims[0]), int(img_dims[1])
    poly = Image.new("1", (w, h))
    drawer = ImageDraw.Draw(poly)
    for polygon in polygons:
        if not polygon:
            continue
        coords = [(float(p[0]), float(p[1])) for p in polygon]
        if len(coords) >= 3:
            drawer.polygon(coords, outline=1, fill=1)
    return np.array(poly, dtype=np.uint8)


def decode_rle_mask(rle):
    """Decode COCO RLE dict to HxW uint8 mask. Prefers pycocotools when present."""
    try:
        from pycocotools import mask as mask_util

        return mask_util.decode(rle).astype(np.uint8)
    except Exception:
        pass

    # Uncompressed RLE fallback (counts as int list)
    h, w = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, str):
        raise RuntimeError(
            "Compressed COCO RLE requires pycocotools. "
            "Install pycocotools or use polygon annotations (default)."
        )
    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    val = 0
    for length in counts:
        if val == 1:
            flat[pos : pos + length] = 1
        pos += length
        val = 1 - val
    return flat.reshape((h, w), order="F")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def build_split(
    split,
    ann_path,
    seg_path,
    out_csv,
    out_samples_csv,
    mask_root,
    use_polygons=True,
    positive_only=True,
):
    if not Path(ann_path).exists() and not Path(seg_path).exists():
        print(f"Skip {split}: missing annotation/segmentation json.")
        return

    annotations = load_json(ann_path) if Path(ann_path).exists() else {}
    segmentations = load_json(seg_path) if Path(seg_path).exists() else {}
    img_ids = sorted(set(annotations) | set(segmentations))

    # optional CheXpert labels (public release: valid.csv)
    label_csv = None
    if split == "valid" and Path(CHEXPERT_TEST_CSV).exists():
        # constants alias: CHEXPERT_TEST_CSV -> CheXpert valid.csv
        label_csv = CHEXPERT_TEST_CSV
    elif split == "test":
        # CheXpert hidden test labels are not public; skip if absent
        candidate = CHEXPERT_DATA_DIR / "test.csv"
        if candidate.exists():
            label_csv = candidate

    chex_labels = None
    if label_csv is not None:
        chex_labels = pd.read_csv(label_csv)
        chex_labels["img_id"] = chex_labels[CHEXPERT_PATH_COL].apply(
            lambda p: "_".join(Path(p).parts[-3:]).replace(".jpg", "")
        )

    rows = []
    sample_rows = []
    mask_split_dir = Path(mask_root) / split
    mask_split_dir.mkdir(parents=True, exist_ok=True)

    n_missing_img = 0
    for img_id in tqdm(img_ids, desc=f"CheXlocalize/{split}"):
        img_path = img_id_to_chexpert_path(img_id)
        if img_path is None:
            n_missing_img += 1
            continue

        ann = annotations.get(img_id, {})
        seg = segmentations.get(img_id, {})
        img_size = ann.get("img_size")
        if img_size is None and seg:
            # RLE size is [h, w]
            for task in CHEXLOCALIZE_TASKS:
                if task in seg and isinstance(seg[task], dict) and "size" in seg[task]:
                    img_size = seg[task]["size"]
                    break
        if img_size is None:
            with Image.open(img_path) as im:
                w, h = im.size
            img_size = [h, w]

        row = {
            "img_id": img_id,
            "Path": img_path,
            "split": split,
            "height": int(img_size[0]),
            "width": int(img_size[1]),
        }

        # attach CheXpert multi-label if available
        if chex_labels is not None:
            match = chex_labels[chex_labels["img_id"] == img_id]
            if len(match):
                for task in CHEXPERT_TASKS:
                    if task in match.columns:
                        row[task] = float(match.iloc[0][task])

        for task in CHEXLOCALIZE_TASKS:
            mask = None
            if use_polygons and task in ann:
                polygons = ann[task]
                if polygons:
                    mask = create_mask_from_polygons(polygons, img_size)
            if mask is None and task in seg:
                try:
                    mask = decode_rle_mask(seg[task])
                except Exception:
                    mask = None
            if mask is None:
                mask = np.zeros((int(img_size[0]), int(img_size[1])), dtype=np.uint8)

            safe_task = task.replace(" ", "_")
            mask_path = mask_split_dir / f"{img_id}__{safe_task}.png"
            Image.fromarray((mask > 0).astype(np.uint8) * 255).save(mask_path)

            has_mask = int((mask > 0).any())
            row[f"mask_{safe_task}"] = str(mask_path.resolve())
            row[f"has_{safe_task}"] = has_mask

            if (not positive_only) or has_mask:
                sample_rows.append(
                    {
                        "img_id": img_id,
                        "Path": img_path,
                        "pathology": task,
                        "mask_path": str(mask_path.resolve()),
                        "has_mask": has_mask,
                        "height": int(img_size[0]),
                        "width": int(img_size[1]),
                        "split": split,
                    }
                )

        rows.append(row)

    df = pd.DataFrame(rows)
    samples = pd.DataFrame(sample_rows)
    if out_csv.exists():
        os.remove(out_csv)
    if out_samples_csv.exists():
        os.remove(out_samples_csv)
    df.to_csv(out_csv, index=False)
    samples.to_csv(out_samples_csv, index=False)

    print(
        f"[{split}] images={len(df)} samples={len(samples)} "
        f"missing_images={n_missing_img}"
    )
    if len(samples):
        print(samples["pathology"].value_counts().to_string())
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_samples_csv}")


def preprocess_chexlocalize(
    force_extract=False,
    use_polygons=True,
    positive_only=True,
):
    extract_chexlocalize_jsons(force=force_extract)

    build_split(
        split="valid",
        ann_path=CHEXLOCALIZE_GT_ANN_VAL,
        seg_path=CHEXLOCALIZE_GT_SEG_VAL,
        out_csv=CHEXLOCALIZE_VALID_CSV,
        out_samples_csv=CHEXLOCALIZE_VALID_SAMPLES_CSV,
        mask_root=CHEXLOCALIZE_MASK_DIR,
        use_polygons=use_polygons,
        positive_only=positive_only,
    )
    build_split(
        split="test",
        ann_path=CHEXLOCALIZE_GT_ANN_TEST,
        seg_path=CHEXLOCALIZE_GT_SEG_TEST,
        out_csv=CHEXLOCALIZE_TEST_CSV,
        out_samples_csv=CHEXLOCALIZE_TEST_SAMPLES_CSV,
        mask_root=CHEXLOCALIZE_MASK_DIR,
        use_polygons=use_polygons,
        positive_only=positive_only,
    )


if __name__ == "__main__":
    parser = ArgumentParser("CheXlocalize localization dataset maker")
    parser.add_argument(
        "--force_extract",
        action="store_true",
        help="Re-extract JSON files from CheXlocalize_files.zip",
    )
    parser.add_argument(
        "--use_rle",
        action="store_true",
        help="Prefer RLE segmentations (needs pycocotools for compressed RLE)",
    )
    parser.add_argument(
        "--include_negatives",
        action="store_true",
        help="Keep (image, pathology) samples with empty GT masks",
    )
    args = parser.parse_args()
    preprocess_chexlocalize(
        force_extract=args.force_extract,
        use_polygons=not args.use_rle,
        positive_only=not args.include_negatives,
    )
