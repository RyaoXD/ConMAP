"""
Zero-shot pathology localization on CheXlocalize.

Aligned with common VL grounding practice (MedKLIP / CheXlocalize / CLIP-style):
  - patch–text cosine similarity maps
  - optional spatial softmax sharpening
  - optional positive-minus-negative contrastive scoring
  - per-pathology threshold search (step 0.01) maximizing IoU (MedKLIP-style)
  - Hit = pointing game (argmax of continuous heatmap in GT)

Run:
  PYTHONPATH=. python ./conmap/models/downstream/zero_shot_localize.py --ckpt_path ...
"""

import os
from argparse import ArgumentParser
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from pytorch_lightning import seed_everything
from torch.utils.data import DataLoader
from tqdm import tqdm

from conmap.constants import (
    CHEXPERT_CLASS_PROMPTS,
    CHEXLOCALIZE_CLASS_PROMPTS,
    CHEXLOCALIZE_TASKS,
)
from conmap.datasets.localization_dataset import (
    CheXlocalizeLocalizationDataset,
    chexlocalize_collate_fn,
)
from conmap.models.conmap.module import ConMAP

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Map CheXlocalize names -> CheXpert prompt templates when available
_CHEXPERT_PROMPT_ALIAS = {
    "Airspace Opacity": None,  # no direct CheXpert competition template
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Pleural Effusion": "Pleural Effusion",
}


def build_rich_prompts(task: str) -> List[str]:
    """Expand CheXpert-style templates when available; else fall back to defaults."""
    alias = _CHEXPERT_PROMPT_ALIAS.get(task)
    prompts = list(CHEXLOCALIZE_CLASS_PROMPTS[task])
    if alias and alias in CHEXPERT_CLASS_PROMPTS:
        templates = CHEXPERT_CLASS_PROMPTS[alias]
        for severity, subtype, location in (
            (s, u, l)
            for s in templates.get("severity", [""])
            for u in templates.get("subtype", [""])
            for l in templates.get("location", [""])
        ):
            parts = [p.strip() for p in (severity, subtype, location) if p.strip()]
            if parts:
                prompts.append(" ".join(parts))
    # short aliases help CLIP-style models
    prompts.extend(
        [
            task,
            f"Findings of {task.lower()}.",
            f"This chest x-ray shows {task.lower()}.",
        ]
    )
    # de-duplicate keep order
    seen = set()
    uniq = []
    for p in prompts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def _tokenize_texts(text_encoder, texts, device):
    tokens = text_encoder.tokenizer(
        list(texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=112,
    )
    ids = tokens["input_ids"].to(device)
    attention_mask = tokens["attention_mask"].to(device)
    token_type_ids = torch.zeros_like(ids)
    return ids, attention_mask, token_type_ids


@torch.no_grad()
def encode_texts(coma: ConMAP, texts, device: torch.device) -> torch.Tensor:
    text_encoder = coma.text_encoder_q
    ids, attention_mask, token_type_ids = _tokenize_texts(text_encoder, texts, device)
    report_feat, _, _, _ = text_encoder(ids, attention_mask, token_type_ids)
    report_emb = text_encoder.global_embed(report_feat)
    return F.normalize(report_emb, p=2, dim=-1)


def infer_patch_grid(num_patches: int) -> Tuple[int, int]:
    side = int(round(num_patches ** 0.5))
    if side * side != num_patches:
        raise ValueError(f"Cannot reshape {num_patches} patches into a square grid")
    return side, side


@torch.no_grad()
def encode_patch_embeddings(coma: ConMAP, imgs: torch.Tensor) -> torch.Tensor:
    _, patch_feat, _ = coma._encode_images(imgs)
    patch_emb = coma.img_encoder_q.local_embed(patch_feat)
    return F.normalize(patch_emb, p=2, dim=-1)


def _minmax_norm(maps: torch.Tensor) -> torch.Tensor:
    flat = maps.view(maps.size(0), -1)
    amin = flat.min(dim=1)[0].view(-1, 1, 1)
    amax = flat.max(dim=1)[0].view(-1, 1, 1)
    return (maps - amin) / (amax - amin + 1e-8)


def similarity_heatmap(
    patch_emb: torch.Tensor,
    text_emb: torch.Tensor,
    out_size: int,
    neg_emb: Optional[torch.Tensor] = None,
    spatial_softmax: bool = True,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Args:
        patch_emb: (B, N, D)
        text_emb: (D,) | (B, D) | (B, P, D)  — P prompt variants use max pooling
        neg_emb: optional same shapes as text_emb
        spatial_softmax: sharpen over patches (common in VL grounding)
    """
    # resolve text to (B, D) via max over prompt bank if needed
    if text_emb.dim() == 1:
        text_emb = text_emb.unsqueeze(0).expand(patch_emb.size(0), -1)
    elif text_emb.dim() == 3:
        # (B, P, D) -> per-patch max over prompts after sim
        sim = torch.einsum("bnd,bpd->bnp", patch_emb, text_emb)  # (B,N,P)
        if neg_emb is not None:
            if neg_emb.dim() == 1:
                neg_emb = neg_emb.unsqueeze(0).expand(patch_emb.size(0), -1)
            if neg_emb.dim() == 2:
                neg_sim = torch.einsum("bnd,bd->bn", patch_emb, neg_emb).unsqueeze(-1)
            else:
                neg_sim = torch.einsum("bnd,bpd->bnp", patch_emb, neg_emb)
                neg_sim = neg_sim.max(dim=-1, keepdim=True)[0]
            sim = sim - neg_sim
        sim = sim.max(dim=-1)[0]  # (B, N)
    else:
        sim = torch.einsum("bnd,bd->bn", patch_emb, text_emb)
        if neg_emb is not None:
            if neg_emb.dim() == 1:
                neg_emb = neg_emb.unsqueeze(0).expand(patch_emb.size(0), -1)
            if neg_emb.dim() == 3:
                neg_sim = torch.einsum("bnd,bpd->bnp", patch_emb, neg_emb).max(dim=-1)[0]
            else:
                neg_sim = torch.einsum("bnd,bd->bn", patch_emb, neg_emb)
            sim = sim - neg_sim

    if spatial_softmax:
        sim = F.softmax(sim / max(temperature, 1e-6), dim=-1)

    h, w = infer_patch_grid(sim.size(1))
    maps = sim.view(-1, 1, h, w)
    maps = F.interpolate(
        maps, size=(out_size, out_size), mode="bilinear", align_corners=False
    ).squeeze(1)
    return _minmax_norm(maps)


def threshold_at_value(heatmaps: torch.Tensor, thr: float) -> torch.Tensor:
    return (heatmaps >= thr).float()


def threshold_heatmap(
    heatmaps: torch.Tensor,
    method: str = "tune",
    percentile: float = 0.9,
    thr: Optional[float] = None,
) -> torch.Tensor:
    if method == "fixed" and thr is not None:
        return threshold_at_value(heatmaps, thr)
    if method == "percentile":
        outs = []
        for i in range(heatmaps.size(0)):
            hm = heatmaps[i]
            t = torch.quantile(hm.flatten(), percentile)
            outs.append((hm >= t).float())
        return torch.stack(outs, dim=0)
    if method == "otsu":
        device = heatmaps.device
        outs = []
        for i in range(heatmaps.size(0)):
            hm = heatmaps[i].detach().cpu().numpy()
            hist, bin_edges = np.histogram(hm.ravel(), bins=256, range=(0.0, 1.0))
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
            total = hm.size
            current_max, best_thr = 0.0, 0.5
            sum_total = float(np.dot(bin_centers, hist))
            weight_bg = 0.0
            sum_bg = 0.0
            for c, p in zip(bin_centers, hist):
                weight_bg += p
                if weight_bg == 0:
                    continue
                weight_fg = total - weight_bg
                if weight_fg == 0:
                    break
                sum_bg += c * p
                mean_bg = sum_bg / weight_bg
                mean_fg = (sum_total - sum_bg) / weight_fg
                between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
                if between > current_max:
                    current_max = between
                    best_thr = c
            outs.append(torch.from_numpy((hm >= best_thr).astype(np.float32)))
        return torch.stack(outs, dim=0).to(device)
    raise ValueError(f"Unknown threshold method: {method}")


def mask_iou(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred.float()
    gt = gt.float()
    inter = (pred * gt).sum(dim=(1, 2))
    union = pred.sum(dim=(1, 2)) + gt.sum(dim=(1, 2)) - inter
    return (inter + eps) / (union + eps)


def mask_dice(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred.float()
    gt = gt.float()
    inter = (pred * gt).sum(dim=(1, 2))
    return (2 * inter + eps) / (pred.sum(dim=(1, 2)) + gt.sum(dim=(1, 2)) + eps)


def hit_rate_from_heatmap(heatmaps: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """
    Pointing Game / CheXlocalize–XBench Hit Rate.

    A hit if the single most-activated pixel (argmax of the continuous heatmap)
    falls inside the ground-truth mask. Independent of binarization threshold.
    See CheXlocalize ``eval.py::get_hitrates`` and XBench Pointing Game.
    """
    b, h, w = heatmaps.shape
    idx = heatmaps.view(b, -1).argmax(dim=1)
    ys = idx // w
    xs = idx % w
    return (gt[torch.arange(b, device=gt.device), ys, xs] > 0.5).float()


def raw_similarity_map(
    patch_emb: torch.Tensor,
    text_emb: torch.Tensor,
    out_size: int,
    neg_emb: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Continuous similarity map WITHOUT spatial softmax — used for Pointing Game.

    Softmax sharpens mass for thresholded IoU but does not change argmax; we still
    keep a dedicated raw map path to match CheXlocalize (argmax on saliency map).
    """
    if text_emb.dim() == 1:
        text_emb = text_emb.unsqueeze(0).expand(patch_emb.size(0), -1)
    if text_emb.dim() == 3:
        sim = torch.einsum("bnd,bpd->bnp", patch_emb, text_emb)
        if neg_emb is not None:
            if neg_emb.dim() == 2:
                neg_sim = torch.einsum("bnd,bd->bn", patch_emb, neg_emb).unsqueeze(-1)
            elif neg_emb.dim() == 1:
                neg_sim = torch.einsum(
                    "bnd,bd->bn",
                    patch_emb,
                    neg_emb.unsqueeze(0).expand(patch_emb.size(0), -1),
                ).unsqueeze(-1)
            else:
                neg_sim = torch.einsum("bnd,bpd->bnp", patch_emb, neg_emb).max(
                    dim=-1, keepdim=True
                )[0]
            sim = sim - neg_sim
        sim = sim.max(dim=-1)[0]
    else:
        sim = torch.einsum("bnd,bd->bn", patch_emb, text_emb)
        if neg_emb is not None:
            if neg_emb.dim() == 1:
                neg_emb = neg_emb.unsqueeze(0).expand(patch_emb.size(0), -1)
            if neg_emb.dim() == 3:
                neg_sim = torch.einsum("bnd,bpd->bnp", patch_emb, neg_emb).max(dim=-1)[0]
            else:
                neg_sim = torch.einsum("bnd,bd->bn", patch_emb, neg_emb)
            sim = sim - neg_sim

    h, w = infer_patch_grid(sim.size(1))
    maps = sim.view(-1, 1, h, w)
    maps = F.interpolate(
        maps, size=(out_size, out_size), mode="bilinear", align_corners=False
    ).squeeze(1)
    return _minmax_norm(maps)


def tune_threshold_for_task(
    heatmaps: torch.Tensor,
    gts: torch.Tensor,
    step: float = 0.01,
) -> Tuple[float, float]:
    """MedKLIP-style: search thr in [0,1] to maximize mean IoU for one pathology."""
    best_thr, best_iou = 0.5, -1.0
    for thr in np.arange(0.0, 1.0 + 1e-8, step):
        pred = threshold_at_value(heatmaps, float(thr))
        iou = mask_iou(pred, gts).mean().item()
        if iou > best_iou:
            best_iou = iou
            best_thr = float(thr)
    return best_thr, best_iou


class CoMAZeroShotLocalizer:
    def __init__(
        self,
        coma: ConMAP,
        use_contrastive: bool = True,
        spatial_softmax: bool = True,
        temperature: float = 0.07,
        prompt_pool: str = "mean",  # mean | max
        rich_prompts: bool = True,
    ):
        self.coma = coma
        self.device = next(coma.parameters()).device
        self.use_contrastive = use_contrastive
        self.spatial_softmax = spatial_softmax
        self.temperature = temperature
        self.prompt_pool = prompt_pool
        self.rich_prompts = rich_prompts

        self.pos_bank: Dict[str, torch.Tensor] = {}
        self.neg_bank: Dict[str, torch.Tensor] = {}
        for task in CHEXLOCALIZE_TASKS:
            prompts = build_rich_prompts(task) if rich_prompts else CHEXLOCALIZE_CLASS_PROMPTS[task]
            embs = encode_texts(coma, prompts, self.device)  # (P, D)
            if prompt_pool == "mean":
                self.pos_bank[task] = F.normalize(embs.mean(dim=0), dim=0)
            else:
                self.pos_bank[task] = embs  # keep (P, D); batched later
            if use_contrastive:
                neg_prompts = [
                    f"No {task.lower()}.",
                    f"No evidence of {task.lower()}.",
                    f"The chest x-ray does not show {task.lower()}.",
                    "No finding.",
                    "The lungs are clear.",
                ]
                neg = encode_texts(coma, neg_prompts, self.device)
                if prompt_pool == "mean":
                    self.neg_bank[task] = F.normalize(neg.mean(dim=0), dim=0)
                else:
                    self.neg_bank[task] = neg

    def _batch_text(self, pathologies: Sequence[str], bank: Dict[str, torch.Tensor]):
        # returns (B, D) or (B, P, D) depending on prompt_pool
        first = bank[pathologies[0]]
        if first.dim() == 1:
            return torch.stack([bank[p] for p in pathologies], dim=0)
        # pad prompt banks to same P
        max_p = max(bank[p].size(0) for p in pathologies)
        d = first.size(-1)
        out = first.new_zeros(len(pathologies), max_p, d)
        for i, p in enumerate(pathologies):
            e = bank[p]
            out[i, : e.size(0)] = e
            if e.size(0) < max_p:
                out[i, e.size(0) :] = e[-1:].expand(max_p - e.size(0), -1)
        return out

    @torch.no_grad()
    def localize_batch(self, imgs, pathologies, out_size: int):
        """
        Returns:
            heatmaps_iou: sharpened maps for thresholded mIoU/Dice
            heatmaps_hit: raw continuous maps for Pointing Game (Hit)
        """
        patch_emb = encode_patch_embeddings(self.coma, imgs)
        pos = self._batch_text(pathologies, self.pos_bank)
        neg = None
        if self.use_contrastive:
            neg = self._batch_text(pathologies, self.neg_bank)

        heatmaps_hit = raw_similarity_map(
            patch_emb, pos, out_size=out_size, neg_emb=neg
        )
        heatmaps_iou = similarity_heatmap(
            patch_emb,
            pos,
            out_size=out_size,
            neg_emb=neg,
            spatial_softmax=self.spatial_softmax,
            temperature=self.temperature,
        )
        return heatmaps_iou, heatmaps_hit


@torch.no_grad()
def collect_predictions(localizer, dataloader):
    """Collect heatmaps/masks/pathologies for threshold tuning + Pointing Game."""
    all_hm_iou, all_hm_hit, all_gt, all_task = [], [], [], []
    localizer.coma.eval()
    for batch in tqdm(dataloader, desc="collect"):
        imgs, masks, pathologies, _ = batch
        imgs = imgs.to(localizer.device)
        masks = masks.to(localizer.device)
        hm_iou, hm_hit = localizer.localize_batch(
            imgs, pathologies, out_size=masks.shape[-1]
        )
        all_hm_iou.append(hm_iou.cpu())
        all_hm_hit.append(hm_hit.cpu())
        all_gt.append(masks.cpu())
        all_task.extend(pathologies)
    return (
        torch.cat(all_hm_iou, 0),
        torch.cat(all_hm_hit, 0),
        torch.cat(all_gt, 0),
        all_task,
    )


def evaluate_with_tuned_thresholds(
    heatmaps_iou: torch.Tensor,
    heatmaps_hit: torch.Tensor,
    gts: torch.Tensor,
    tasks: List[str],
    split: str = "valid",
    thr_step: float = 0.01,
) -> Dict[str, float]:
    """
    Per-pathology threshold search (XBench / MedKLIP).
    Hit: Pointing Game on continuous heatmap (CheXlocalize / XBench).

    mIoU / mDice / Hit are macro averages: mean of per-class means
    (not micro / sample-weighted), matching common paper reporting.
    """
    metrics: Dict[str, float] = {}
    class_iou, class_dice, class_hit, class_cover = [], [], [], []
    total_pairs = 0

    for task in CHEXLOCALIZE_TASKS:
        idx = [i for i, t in enumerate(tasks) if t == task]
        n = len(idx)
        metrics[f"{split}_{task}_n"] = float(n)
        if not idx:
            continue
        total_pairs += n
        hm_iou = heatmaps_iou[idx]
        hm_hit = heatmaps_hit[idx]
        gt = gts[idx]
        thr, _ = tune_threshold_for_task(hm_iou, gt, step=thr_step)
        pred = threshold_at_value(hm_iou, thr)
        ious = mask_iou(pred, gt)
        dices = mask_dice(pred, gt)
        hits = hit_rate_from_heatmap(hm_hit, gt)
        covers = pred.mean(dim=(1, 2))

        iou_m = float(ious.mean())
        dice_m = float(dices.mean())
        hit_m = float(hits.mean())
        cover_m = float(covers.mean())
        metrics[f"{split}_{task}_iou"] = iou_m
        metrics[f"{split}_{task}_dice"] = dice_m
        metrics[f"{split}_{task}_hit"] = hit_m
        metrics[f"{split}_{task}_thr"] = thr
        metrics[f"{split}_{task}_pred_cover"] = cover_m

        class_iou.append(iou_m)
        class_dice.append(dice_m)
        class_hit.append(hit_m)
        class_cover.append(cover_m)

    metrics[f"{split}_n_pairs"] = float(total_pairs)
    metrics[f"{split}_miou"] = float(np.mean(class_iou)) if class_iou else 0.0
    metrics[f"{split}_mdice"] = float(np.mean(class_dice)) if class_dice else 0.0
    metrics[f"{split}_hit_rate"] = float(np.mean(class_hit)) if class_hit else 0.0
    metrics[f"{split}_pred_cover"] = float(np.mean(class_cover)) if class_cover else 0.0
    return metrics


def print_metrics(metrics: Dict[str, float], split: str, args) -> None:
    print(
        f"config: spatial_softmax={not args.no_spatial_softmax} "
        f"contrastive={not args.no_contrastive} "
        f"prompt_pool={args.prompt_pool} T={args.temperature}"
    )
    print("Hit = Pointing Game (argmax in GT), same as CheXlocalize / XBench")
    print("mIoU/mDice/Hit = macro mean over pathologies (equal weight per class)")
    n_pairs = int(metrics.get(f"{split}_n_pairs", 0))
    print(f"{split}_n_pairs: {n_pairs}")
    for key in (
        f"{split}_miou",
        f"{split}_mdice",
        f"{split}_hit_rate",
        f"{split}_pred_cover",
    ):
        print(f"{key}: {metrics[key]*100:.2f}")

    print("--- per-pathology ---")
    header = f"{'pathology':<28} {'n':>5} {'iou':>8} {'dice':>8} {'hit':>8} {'thr':>6}"
    print(header)
    print("-" * len(header))
    for task in CHEXLOCALIZE_TASKS:
        n = int(metrics.get(f"{split}_{task}_n", 0))
        iou_k = f"{split}_{task}_iou"
        if iou_k not in metrics:
            print(f"{task:<28} {n:>5} {'—':>8} {'—':>8} {'—':>8} {'—':>6}")
            continue
        print(
            f"{task:<28} {n:>5} "
            f"{metrics[iou_k]*100:>8.2f} "
            f"{metrics[f'{split}_{task}_dice']*100:>8.2f} "
            f"{metrics[f'{split}_{task}_hit']*100:>8.2f} "
            f"{metrics[f'{split}_{task}_thr']:>6.2f}"
        )


def build_dataloader(args):
    transform = T.Compose(
        [T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )
    dataset = CheXlocalizeLocalizationDataset(
        split=args.split,
        transform=transform,
        data_pct=args.data_pct,
        imsize=args.imsize,
        positive_only=not args.include_negatives,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=chexlocalize_collate_fn,
    )


def cli_main():
    parser = ArgumentParser("Zero-shot pathology localization on CheXlocalize")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="/mnt/sdb/kxm/coma_ckpts/coma/full_coma/2026_05_31_12_34_06/epoch=28-step=45790.ckpt",
    )
    parser.add_argument("--split", type=str, default="valid", choices=["valid", "test"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--data_pct", type=float, default=1.0)
    parser.add_argument("--imsize", type=int, default=224)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument(
        "--no_spatial_softmax",
        action="store_true",
        help="Disable spatial softmax sharpening of similarity maps",
    )
    parser.add_argument(
        "--no_contrastive",
        action="store_true",
        help="Disable positive-minus-negative text scoring",
    )
    parser.add_argument(
        "--prompt_pool",
        type=str,
        default="mean",
        choices=["mean", "max"],
        help="Aggregate multiple prompts: mean prototype or per-patch max",
    )
    parser.add_argument(
        "--simple_prompts",
        action="store_true",
        help="Use short default prompts only (no CheXpert template expansion)",
    )
    parser.add_argument("--thr_step", type=float, default=0.01)
    parser.add_argument("--include_negatives", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloader = build_dataloader(args)

    coma = ConMAP.load_from_checkpoint(args.ckpt_path, strict=False)
    coma.to(device)
    coma.eval()
    for p in coma.parameters():
        p.requires_grad = False

    localizer = CoMAZeroShotLocalizer(
        coma=coma,
        use_contrastive=not args.no_contrastive,
        spatial_softmax=not args.no_spatial_softmax,
        temperature=args.temperature,
        prompt_pool=args.prompt_pool,
        rich_prompts=not args.simple_prompts,
    )

    heatmaps_iou, heatmaps_hit, gts, tasks = collect_predictions(localizer, dataloader)
    metrics = evaluate_with_tuned_thresholds(
        heatmaps_iou,
        heatmaps_hit,
        gts,
        tasks,
        split=args.split,
        thr_step=args.thr_step,
    )
    print_metrics(metrics, args.split, args)


if __name__ == "__main__":
    cli_main()
