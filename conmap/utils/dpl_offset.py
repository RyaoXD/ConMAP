"""Shuffled Dynamic Offset utilities for DPL ablation.

Supports:
  - normal:   Q_i = Q_g + Delta_Q_i
  - shuffled: Q_i = Q_g + Delta_Q_{pi(i)},  pi(i) != i

Donor mappings are built per dataset split (no cross-split leakage) and stay
fixed for a given (shuffle_seed, shuffle_trial) across epochs.
"""

from __future__ import annotations

import logging
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

VALID_DPL_OFFSET_MODES = ("normal", "shuffled")


def resolve_dpl_offset_mode(mode: Optional[str]) -> str:
    if mode is None:
        return "normal"
    mode = str(mode).strip().lower()
    if mode not in VALID_DPL_OFFSET_MODES:
        raise ValueError(
            f"Unknown dpl_offset_mode={mode!r}; "
            f"expected one of {VALID_DPL_OFFSET_MODES}"
        )
    return mode


def shuffle_trial_seed(shuffle_seed: int, shuffle_trial: int) -> int:
    """Deterministic seed for a shuffle trial."""
    return int(shuffle_seed) + 10007 * int(shuffle_trial)


def build_derangement(n: int, seed: int) -> np.ndarray:
    """Return a derangement pi of range(n) with pi[i] != i for all i."""
    if n < 2:
        raise ValueError(
            f"Shuffled Dynamic Offset requires at least 2 samples, got n={n}"
        )
    rng = np.random.RandomState(int(seed))
    idx = np.arange(n)
    for _ in range(10000):
        pi = rng.permutation(n)
        if not np.any(pi == idx):
            return pi.astype(np.int64)
    # Guaranteed derangement for n >= 2
    pi = np.roll(idx, 1)
    assert not np.any(pi == idx), "cyclic shift must be a derangement for n>=2"
    return pi.astype(np.int64)


def count_fixed_points(permutation: np.ndarray) -> int:
    perm = np.asarray(permutation)
    return int(np.sum(perm == np.arange(len(perm))))


def apply_queries(
    global_queries: Optional[torch.Tensor],
    dynamic_offset: torch.Tensor,
) -> torch.Tensor:
    """Keep additive DPL relation: queries = global_queries + dynamic_offset."""
    if dynamic_offset.dim() != 3:
        raise ValueError(
            f"dynamic_offset must be (B, N_q, D), got {tuple(dynamic_offset.shape)}"
        )
    if global_queries is None:
        return dynamic_offset
    gq = global_queries
    if gq.dim() == 2:
        gq = gq.unsqueeze(0).expand(dynamic_offset.size(0), -1, -1)
    elif gq.dim() == 3 and gq.size(0) == 1:
        gq = gq.expand(dynamic_offset.size(0), -1, -1)
    if gq.shape != dynamic_offset.shape:
        raise ValueError(
            f"global_queries shape {tuple(gq.shape)} incompatible with "
            f"dynamic_offset shape {tuple(dynamic_offset.shape)}"
        )
    return gq + dynamic_offset


def compute_dynamic_offset(
    meta_net: nn.Module,
    patch_embed: nn.Module,
    imgs: torch.Tensor,
    num_queries: int,
    feat_dim: int,
) -> torch.Tensor:
    """Delta_Q_i = f_q(mean_patch(imgs_i)), shape (B, N_q, D)."""
    v_i = patch_embed(imgs).mean(dim=1)
    delta = meta_net(v_i).view(imgs.size(0), num_queries, feat_dim)
    return delta


class IndexedDataset(Dataset):
    """Wrap a dataset so __getitem__ also returns the sample index."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        item = self.dataset[index]
        if isinstance(item, dict):
            out = dict(item)
            out["dpl_index"] = int(index)
            return out
        if isinstance(item, tuple):
            return item + (int(index),)
        return item, int(index)


def extract_imgs_and_indices(batch) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Pull images (and optional dpl_index) from classification/seg/det batches."""
    if isinstance(batch, dict):
        imgs = batch["imgs"]
        idx = batch.get("dpl_index", None)
        if idx is not None and not torch.is_tensor(idx):
            idx = torch.as_tensor(idx, dtype=torch.long)
        return imgs, idx
    if isinstance(batch, (list, tuple)):
        if len(batch) == 3 and (
            torch.is_tensor(batch[2]) or isinstance(batch[2], (int, np.integer))
        ):
            # (x, y, index) or similar
            imgs, idx = batch[0], batch[2]
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, dtype=torch.long)
            return imgs, idx
        return batch[0], None
    raise TypeError(f"Unsupported batch type: {type(batch)}")


def unpack_cls_seg_batch(batch):
    """Return (x, y, optional_index) for classifier/segmenter batches."""
    if isinstance(batch, (list, tuple)):
        if len(batch) == 3:
            return batch[0], batch[1], batch[2]
        if len(batch) == 2:
            return batch[0], batch[1], None
    raise TypeError(f"Expected 2- or 3-tuple batch, got {type(batch)}")


@torch.no_grad()
def build_offset_cache(
    meta_net: nn.Module,
    patch_embed: nn.Module,
    dataset: Dataset,
    num_queries: int,
    feat_dim: int,
    batch_size: int = 32,
    num_workers: int = 0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute Delta_Q for every sample in dataset order (stable cache)."""
    if device is None:
        device = next(meta_net.parameters()).device
    was_training = meta_net.training
    meta_net.eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    chunks = []
    for batch in loader:
        if isinstance(batch, dict):
            imgs = batch["imgs"]
        elif isinstance(batch, (list, tuple)):
            imgs = batch[0]
        else:
            raise TypeError(f"Unsupported cache batch type: {type(batch)}")
        imgs = imgs.to(device, non_blocking=True)
        delta = compute_dynamic_offset(
            meta_net, patch_embed, imgs, num_queries, feat_dim
        )
        chunks.append(delta.detach().cpu())

    if was_training:
        meta_net.train()
    if not chunks:
        raise RuntimeError("Empty dataset while building DPL offset cache")
    cache = torch.cat(chunks, dim=0)
    assert cache.size(0) == len(dataset), (
        f"Offset cache size {cache.size(0)} != dataset size {len(dataset)}"
    )
    return cache


def log_dpl_offset_run(
    *,
    mode: str,
    dataset: str,
    split: str,
    shuffle_seed: int,
    shuffle_trial: int,
    sample_count: int,
    fixed_point_count: int,
    checkpoint: str,
    extra: Optional[Mapping[str, object]] = None,
) -> None:
    msg = (
        f"[DPL-Offset] mode={mode} dataset={dataset} split={split} "
        f"shuffle_seed={shuffle_seed} shuffle_trial={shuffle_trial} "
        f"sample_count={sample_count} fixed_point_count={fixed_point_count} "
        f"checkpoint={checkpoint}"
    )
    if extra:
        extra_str = " ".join(f"{k}={v}" for k, v in extra.items())
        msg = f"{msg} {extra_str}"
    print(msg, flush=True)
    logger.info(msg)


class DPLPromptBuilder(nn.Module):
    """Build per-image query prompts with optional shuffled dynamic offsets."""

    def __init__(
        self,
        global_query: Optional[nn.Parameter],
        meta_net: Optional[nn.Module],
        patch_embed: nn.Module,
        num_queries: int,
        feat_dim: int,
        mode: str = "normal",
        shuffle_seed: int = 42,
        shuffle_trial: int = 0,
    ):
        super().__init__()
        self.mode = resolve_dpl_offset_mode(mode)
        self.shuffle_seed = int(shuffle_seed)
        self.shuffle_trial = int(shuffle_trial)
        self.num_queries = int(num_queries)
        self.feat_dim = int(feat_dim)
        # Shared refs from CoMA (not re-registered; frozen for downstream).
        self.patch_embed = patch_embed
        self.global_query = global_query
        if self.global_query is not None:
            self.global_query.requires_grad_(False)
        self.meta_net = meta_net
        if self.meta_net is not None:
            for p in self.meta_net.parameters():
                p.requires_grad = False
            self.meta_net.eval()

        # split -> CPU tensor (N, N_q, D)
        self._offset_caches: Dict[str, torch.Tensor] = {}
        # split -> numpy derangement
        self._permutations: Dict[str, np.ndarray] = {}
        self._split_sizes: Dict[str, int] = {}

        if self.mode == "shuffled" and self.meta_net is None:
            raise ValueError(
                "dpl_offset_mode=shuffled requires a trained prompt_meta_net "
                "(dynamic_prompt / DPL)"
            )

    @property
    def uses_dynamic(self) -> bool:
        return self.meta_net is not None

    def has_split(self, split: str) -> bool:
        return split in self._offset_caches

    def register_split(
        self,
        split: str,
        offset_cache: torch.Tensor,
        permutation: Optional[np.ndarray] = None,
    ) -> None:
        if offset_cache.dim() != 3:
            raise ValueError(
                f"offset_cache must be (N, N_q, D), got {tuple(offset_cache.shape)}"
            )
        n = offset_cache.size(0)
        if self.mode == "shuffled":
            if permutation is None:
                seed = shuffle_trial_seed(self.shuffle_seed, self.shuffle_trial)
                permutation = build_derangement(n, seed)
            permutation = np.asarray(permutation, dtype=np.int64)
            if permutation.shape != (n,):
                raise ValueError(
                    f"permutation length {len(permutation)} != cache size {n}"
                )
            fp = count_fixed_points(permutation)
            if fp != 0:
                raise AssertionError(
                    f"Derangement for split={split} has {fp} fixed points"
                )
            self._permutations[split] = permutation
        else:
            self._permutations[split] = np.arange(n, dtype=np.int64)
        self._offset_caches[split] = offset_cache.detach().cpu().contiguous()
        self._split_sizes[split] = n

    def get_permutation(self, split: str) -> np.ndarray:
        return self._permutations[split]

    def forward(
        self,
        imgs: torch.Tensor,
        *,
        split: Optional[str] = None,
        indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return query prompts (B, N_q, D) for the given images."""
        if self.meta_net is None:
            if self.global_query is None:
                raise RuntimeError("No global_query and no meta_net configured")
            b = imgs.size(0)
            return self.global_query.unsqueeze(0).expand(b, -1, -1).to(
                device=imgs.device, dtype=imgs.dtype
            )

        if self.mode == "normal":
            delta = compute_dynamic_offset(
                self.meta_net,
                self.patch_embed,
                imgs,
                self.num_queries,
                self.feat_dim,
            )
        else:
            if split is None or indices is None:
                raise RuntimeError(
                    "shuffled mode requires split name and sample indices"
                )
            if split not in self._offset_caches:
                raise RuntimeError(
                    f"No offset cache registered for split={split!r}. "
                    "Caches are split-specific to prevent train/val/test leakage."
                )
            idx = indices.detach().long().cpu()
            if idx.dim() != 1 or idx.numel() != imgs.size(0):
                raise ValueError(
                    f"indices shape {tuple(idx.shape)} incompatible with "
                    f"batch size {imgs.size(0)}"
                )
            n = self._split_sizes[split]
            if int(idx.min()) < 0 or int(idx.max()) >= n:
                raise IndexError(
                    f"Sample indices out of range for split={split} "
                    f"(size={n}): min={int(idx.min())} max={int(idx.max())}"
                )
            donors = self._permutations[split][idx.numpy()]
            # No self-mapping
            if np.any(donors == idx.numpy()):
                raise AssertionError(
                    f"Found recipient==donor in split={split}"
                )
            delta = self._offset_caches[split][donors].to(
                device=imgs.device, dtype=imgs.dtype
            )
            assert delta.shape == (
                imgs.size(0), self.num_queries, self.feat_dim
            ), (
                f"Shuffled offset shape {tuple(delta.shape)} invalid"
            )

        gq = None
        if self.global_query is not None:
            gq = self.global_query.to(device=imgs.device, dtype=imgs.dtype)
        return apply_queries(gq, delta)


def add_dpl_offset_args(parser):
    """CLI flags shared by downstream entrypoints."""
    parser.add_argument(
        "--dpl_offset_mode",
        type=str,
        default="normal",
        choices=list(VALID_DPL_OFFSET_MODES),
        help="DPL dynamic offset mode: normal (Q_g+Delta_i) or shuffled "
             "(Q_g+Delta_pi(i)). Default normal preserves prior Full-DPL behavior.",
    )
    parser.add_argument(
        "--dpl_shuffle_seed",
        type=int,
        default=42,
        help="Base seed for shuffled donor mapping (with dpl_shuffle_trial).",
    )
    parser.add_argument(
        "--dpl_shuffle_trial",
        type=int,
        default=0,
        help="Shuffle trial id; effective seed = shuffle_seed + 10007 * trial.",
    )
    return parser


def prepare_dpl_prompt_builder(
    coma: nn.Module,
    mode: str = "normal",
    shuffle_seed: int = 42,
    shuffle_trial: int = 0,
) -> Optional[DPLPromptBuilder]:
    """Build a DPLPromptBuilder from a loaded CoMA checkpoint module.

    Returns None when the checkpoint has neither static nor dynamic prompts.
    """
    global_q = getattr(coma, "global_query_prompt", None)
    if global_q is None:
        global_q = getattr(coma, "prompt_vector", None)
    meta_net = getattr(coma, "prompt_meta_net", None)
    if global_q is None and meta_net is None:
        return None

    use_static, use_dynamic = coma._resolve_prompt_flags()
    if not use_static and not use_dynamic:
        return None

    num_queries = coma._num_query_prompts()
    feat_dim = coma.img_encoder_q.feature_dim
    patch_embed = coma.img_encoder_q.model.patch_embed
    # Only keep components that the ckpt actually uses
    if not use_static:
        global_q = None
    if not use_dynamic:
        meta_net = None

    builder = DPLPromptBuilder(
        global_query=global_q,
        meta_net=meta_net,
        patch_embed=patch_embed,
        num_queries=num_queries,
        feat_dim=feat_dim,
        mode=mode if meta_net is not None else "normal",
        shuffle_seed=shuffle_seed,
        shuffle_trial=shuffle_trial,
    )
    return builder


def setup_shuffled_split_caches(
    builder: DPLPromptBuilder,
    split_datasets: Mapping[str, Dataset],
    *,
    dataset_name: str,
    checkpoint: str,
    batch_size: int = 32,
    num_workers: int = 0,
    device: Optional[torch.device] = None,
) -> None:
    """Build per-split offset caches and derangements; log required fields."""
    if builder.mode != "shuffled":
        return
    if builder.meta_net is None:
        raise RuntimeError("Cannot shuffle offsets without prompt_meta_net")

    for split, ds in split_datasets.items():
        cache = build_offset_cache(
            builder.meta_net,
            builder.patch_embed,
            ds,
            builder.num_queries,
            builder.feat_dim,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
        )
        seed = shuffle_trial_seed(builder.shuffle_seed, builder.shuffle_trial)
        # Mix split name into seed so train/val/test mappings differ but stay
        # reproducible; still no cross-split donor reuse because caches are
        # separate.
        split_seed = seed + {"train": 0, "valid": 1, "val": 1, "test": 2}.get(
            split, abs(hash(split)) % 1000
        )
        perm = build_derangement(len(ds), split_seed)
        builder.register_split(split, cache, perm)
        log_dpl_offset_run(
            mode=builder.mode,
            dataset=dataset_name,
            split=split,
            shuffle_seed=builder.shuffle_seed,
            shuffle_trial=builder.shuffle_trial,
            sample_count=len(ds),
            fixed_point_count=count_fixed_points(perm),
            checkpoint=checkpoint,
            extra={
                "effective_seed": split_seed,
                "offset_shape": tuple(cache.shape),
                "offset_dtype": str(cache.dtype),
            },
        )


def make_eval_dataset(datamodule, split: str) -> Dataset:
    """Recreate a split dataset with eval transforms (no train aug).

    Dataset construction is seeded so index-aligned offset caches match the
    subsets used by DataModule loaders (important when data_pct < 1 or when
    datasets sample internally with numpy RNG).
    """
    if datamodule.transforms:
        transform = datamodule.transforms(False, datamodule.crop_size)
    else:
        transform = None
    split_name = "valid" if split in ("val", "valid") else split
    rng_state = np.random.get_state()
    np.random.seed(42)
    try:
        return datamodule.dataset(
            split=split_name,
            transform=transform,
            data_pct=datamodule.data_pct,
            rewrite=datamodule.rewrite,
            concept_decompose=datamodule.concept_decompose,
            text_split_mode=datamodule.text_split_mode,
        )
    finally:
        np.random.set_state(rng_state)
