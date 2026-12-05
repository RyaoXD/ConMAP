"""Evaluate fine-tuned CheXpert / NIH classifiers and report per-class AUC.

Usage examples:
  python ./conmap/models/downstream/eval_classifier_auc.py \\
    --classifier_ckpt /path/to/chexpert/.../epoch=*.ckpt

  python ./conmap/models/downstream/eval_classifier_auc.py \\
    --classifier_ckpt /path/to/nih/.../epoch=*.ckpt \\
    --split test --batch_size 48
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from conmap.constants import CHEXPERT_COMPETITION_TASKS, NIH_CLASS_NAMES
from conmap.datasets.classification_dataset import (
    CheXpertImageDataset,
    NIHChestXray14ImageDataset,
)
from conmap.datasets.data_module import DataModule
from conmap.datasets.transforms import DataTransforms, Moco2Transform
from conmap.models.conmap.module import ConMAP
from conmap.models.downstream.ssl_classifier import SSLFineTuner
from conmap.utils.dpl_downstream import configure_dpl_for_downstream, resolve_prompt_for_batch
from conmap.utils.dpl_offset import unpack_cls_seg_batch


def _resolve_ckpt(path: str) -> str:
    """Expand globs; prefer best ``epoch=*.ckpt`` over ``last.ckpt``."""
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        epoch_ckpts = sorted(glob.glob(os.path.join(path, "epoch=*.ckpt")))
        if epoch_ckpts:
            return epoch_ckpts[-1]
        last = os.path.join(path, "last.ckpt")
        if os.path.isfile(last):
            return last
        nested = sorted(glob.glob(os.path.join(path, "*", "epoch=*.ckpt")))
        if nested:
            return nested[-1]
        raise FileNotFoundError(f"No .ckpt found under directory: {path}")
    matches = sorted(glob.glob(path))
    if not matches:
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    epoch_matches = [m for m in matches if "epoch=" in os.path.basename(m)]
    return (epoch_matches or matches)[-1]


def _class_names(dataset: str) -> List[str]:
    if dataset == "chexpert":
        return list(CHEXPERT_COMPETITION_TASKS)
    if dataset in ("nih", "nih14", "chestxray14"):
        return list(NIH_CLASS_NAMES)
    raise ValueError(f"Unsupported dataset for per-class AUC: {dataset}")


def _build_datamodule(dataset: str, data_pct: float, batch_size: int, num_workers: int):
    if dataset == "chexpert":
        return DataModule(
            CheXpertImageDataset,
            None,
            Moco2Transform,
            data_pct,
            batch_size,
            num_workers,
            downstream=True,
        )
    if dataset in ("nih", "nih14", "chestxray14"):
        return DataModule(
            NIHChestXray14ImageDataset,
            None,
            DataTransforms,
            data_pct,
            batch_size,
            num_workers,
            downstream=True,
        )
    raise ValueError(f"Unsupported dataset: {dataset}")


def per_class_auc(
    probs: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    aucs: List[float] = []
    for i, name in enumerate(class_names):
        y_true = labels[:, i]
        y_score = probs[:, i]
        if len(np.unique(y_true)) < 2:
            metrics[name] = float("nan")
            continue
        auc = float(roc_auc_score(y_true, y_score))
        metrics[name] = auc
        aucs.append(auc)
    metrics["macro"] = float(np.mean(aucs)) if aucs else float("nan")
    return metrics


def format_table(metrics: Dict[str, float], class_names: Sequence[str]) -> str:
    rows = [("Class", "AUC")]
    for name in class_names:
        val = metrics.get(name, float("nan"))
        rows.append((name, f"{val * 100:.2f}" if val == val else "N/A"))
    rows.append(("Macro", f"{metrics['macro'] * 100:.2f}"))
    w0 = max(len(r[0]) for r in rows)
    w1 = max(len(r[1]) for r in rows)
    lines = [f"{r[0]:<{w0}}  {r[1]:>{w1}}" for r in rows]
    sep = "-" * (w0 + w1 + 2)
    lines.insert(1, sep)
    lines.insert(-1, sep)
    return "\n".join(lines)


def load_classifier(
    classifier_ckpt: str,
    device: torch.device,
    *,
    pretrained_ckpt: Optional[str] = None,
    dataset: Optional[str] = None,
    data_pct: Optional[float] = None,
    batch_size: int = 48,
    num_workers: int = 8,
    dpl_offset_mode: Optional[str] = None,
    dpl_shuffle_seed: Optional[int] = None,
    dpl_shuffle_trial: Optional[int] = None,
):
    ckpt_path = _resolve_ckpt(classifier_ckpt)
    ck = torch.load(ckpt_path, map_location="cpu")
    hp = ck.get("hyper_parameters", {})

    dataset = dataset or hp.get("dataset")
    if dataset is None:
        raise ValueError("dataset not in checkpoint; pass --dataset")
    data_pct = float(data_pct if data_pct is not None else hp.get("data_pct", 1.0))
    pretrained = pretrained_ckpt or hp.get("ckpt_path")
    if not pretrained:
        raise ValueError("pretrained CoMA ckpt_path missing; pass --pretrained_ckpt")

    num_classes = int(hp.get("num_classes", len(_class_names(dataset))))
    multilabel = bool(hp.get("multilabel", True))

    args = argparse.Namespace(
        ckpt_path=pretrained,
        dataset=dataset,
        data_pct=data_pct,
        batch_size=batch_size,
        num_workers=num_workers,
        dpl_offset_mode=dpl_offset_mode or hp.get("dpl_offset_mode", "normal"),
        dpl_shuffle_seed=int(
            dpl_shuffle_seed
            if dpl_shuffle_seed is not None
            else hp.get("dpl_shuffle_seed", 42)
        ),
        dpl_shuffle_trial=int(
            dpl_shuffle_trial
            if dpl_shuffle_trial is not None
            else hp.get("dpl_shuffle_trial", 0)
        ),
    )

    datamodule = _build_datamodule(dataset, data_pct, batch_size, num_workers)
    coma = ConMAP.load_from_checkpoint(pretrained, strict=False)
    dpl_builder = configure_dpl_for_downstream(coma, datamodule, args, device=device)

    model = SSLFineTuner(
        backbone=coma.img_encoder_q,
        model_name=coma.hparams.img_encoder,
        prompt=coma.prompt_vector,
        dpl_prompt_builder=dpl_builder,
        in_features=coma.img_encoder_q.feature_dim,
        num_classes=num_classes,
        multilabel=multilabel,
    )
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    if missing:
        print(f"[warn] missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        print(f"[warn] unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

    meta = {
        "classifier_ckpt": ckpt_path,
        "pretrained_ckpt": pretrained,
        "dataset": dataset,
        "data_pct": data_pct,
        "num_classes": num_classes,
        "dpl_offset_mode": args.dpl_offset_mode,
        "class_names": _class_names(dataset),
    }
    return model, datamodule, meta


@torch.no_grad()
def infer(
    model: SSLFineTuner,
    loader: DataLoader,
    device: torch.device,
    split: str = "test",
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    model.to(device)
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    for batch in tqdm(loader, desc="infer", leave=False):
        x, y, indices = unpack_cls_seg_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if indices is not None and not torch.is_tensor(indices):
            indices = torch.as_tensor(indices, device=device)
        elif indices is not None:
            indices = indices.to(device)

        prompt = resolve_prompt_for_batch(
            model.dpl_prompt_builder,
            model.prompt,
            x,
            split=split,
            indices=indices,
        )
        feats, _, _ = model.backbone(x, prompt)
        feats = feats.view(feats.size(0), -1)
        logits = model.linear_layer(feats)
        all_probs.append(torch.sigmoid(logits).float().cpu().numpy())
        all_labels.append(y.float().cpu().numpy())

    return np.concatenate(all_probs, axis=0), np.concatenate(all_labels, axis=0)


def main():
    parser = argparse.ArgumentParser(
        description="Per-class AUC for CheXpert / NIH linear classifiers"
    )
    parser.add_argument(
        "--classifier_ckpt",
        type=str,
        required=True,
        help="Fine-tuned SSLFineTuner ckpt, run dir, or glob",
    )
    parser.add_argument(
        "--pretrained_ckpt",
        type=str,
        default=None,
        help="Override CoMA pretrain ckpt (default: read from classifier hparams)",
    )
    parser.add_argument("--dataset", type=str, default=None, help="chexpert | nih")
    parser.add_argument("--data_pct", type=float, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["test", "valid"])
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dpl_offset_mode", type=str, default=None)
    parser.add_argument("--dpl_shuffle_seed", type=int, default=None)
    parser.add_argument("--dpl_shuffle_trial", type=int, default=None)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model, datamodule, meta = load_classifier(
        args.classifier_ckpt,
        device,
        pretrained_ckpt=args.pretrained_ckpt,
        dataset=args.dataset,
        data_pct=args.data_pct,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        dpl_offset_mode=args.dpl_offset_mode,
        dpl_shuffle_seed=args.dpl_shuffle_seed,
        dpl_shuffle_trial=args.dpl_shuffle_trial,
    )

    loader = (
        datamodule.test_dataloader()
        if args.split == "test"
        else datamodule.val_dataloader()
    )

    print(
        f"dataset={meta['dataset']} data_pct={meta['data_pct']} "
        f"split={args.split}\n"
        f"classifier={meta['classifier_ckpt']}\n"
        f"pretrained={meta['pretrained_ckpt']}"
    )

    probs, labels = infer(model, loader, device, split=args.split)
    metrics = per_class_auc(probs, labels, meta["class_names"])
    print()
    print(format_table(metrics, meta["class_names"]))


if __name__ == "__main__":
    main()
