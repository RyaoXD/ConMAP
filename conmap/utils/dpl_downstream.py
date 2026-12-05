"""Helpers to wire DPL (normal / shuffled) into existing downstream scripts."""

from __future__ import annotations

from typing import Optional

import torch
from pytorch_lightning import LightningModule

from conmap.utils.dpl_offset import (
    DPLPromptBuilder,
    log_dpl_offset_run,
    make_eval_dataset,
    prepare_dpl_prompt_builder,
    resolve_dpl_offset_mode,
    setup_shuffled_split_caches,
)


def configure_dpl_for_downstream(
    coma,
    datamodule,
    args,
    device: Optional[torch.device] = None,
) -> Optional[DPLPromptBuilder]:
    """Attach DPL prompt builder; build per-split caches when shuffled.

    Logs mode / dataset / split / seed / trial / counts / checkpoint.
    Enables ``datamodule.return_index`` when shuffled so donor lookup is stable.
    """
    mode = resolve_dpl_offset_mode(getattr(args, "dpl_offset_mode", "normal"))
    shuffle_seed = int(getattr(args, "dpl_shuffle_seed", 42))
    shuffle_trial = int(getattr(args, "dpl_shuffle_trial", 0))
    ckpt = str(getattr(args, "ckpt_path", ""))
    dataset_name = str(getattr(args, "dataset", "unknown"))

    builder = prepare_dpl_prompt_builder(
        coma,
        mode=mode,
        shuffle_seed=shuffle_seed,
        shuffle_trial=shuffle_trial,
    )
    if builder is None:
        print(
            f"[DPL-Offset] mode={mode} dataset={dataset_name} "
            f"checkpoint={ckpt} (no prompt / DPL in checkpoint; "
            "using plain backbone)",
            flush=True,
        )
        return None

    if not builder.uses_dynamic:
        log_dpl_offset_run(
            mode="normal",
            dataset=dataset_name,
            split="all",
            shuffle_seed=shuffle_seed,
            shuffle_trial=shuffle_trial,
            sample_count=-1,
            fixed_point_count=0,
            checkpoint=ckpt,
            extra={"note": "static_prompt_only"},
        )
        return builder

    if builder.mode == "normal":
        log_dpl_offset_run(
            mode="normal",
            dataset=dataset_name,
            split="all",
            shuffle_seed=shuffle_seed,
            shuffle_trial=shuffle_trial,
            sample_count=-1,
            fixed_point_count=0,
            checkpoint=ckpt,
            extra={"note": "full_dpl_matched_offsets"},
        )
        return builder

    # shuffled: need indices + per-split caches (eval transform, no aug)
    datamodule.return_index = True
    if device is None:
        device = next(coma.parameters()).device

    split_datasets = {
        "train": make_eval_dataset(datamodule, "train"),
        "valid": make_eval_dataset(datamodule, "valid"),
        "test": make_eval_dataset(datamodule, "test"),
    }
    setup_shuffled_split_caches(
        builder,
        split_datasets,
        dataset_name=dataset_name,
        checkpoint=ckpt,
        batch_size=min(getattr(args, "batch_size", 32), 32),
        num_workers=min(getattr(args, "num_workers", 0), 4),
        device=device,
    )
    return builder


def resolve_prompt_for_batch(
    builder: Optional[DPLPromptBuilder],
    static_prompt,
    imgs: torch.Tensor,
    *,
    split: str,
    indices: Optional[torch.Tensor] = None,
):
    """Resolve query prompts for a downstream batch.

    Prefer DPL builder when available; otherwise fall back to static prompt.
    """
    if builder is None:
        return static_prompt
    split_key = "valid" if split in ("val", "valid") else split
    return builder(imgs, split=split_key, indices=indices)


def bind_builder_to_lightning_module(
    model: LightningModule,
    builder: Optional[DPLPromptBuilder],
    static_prompt=None,
) -> None:
    """Store builder on a LightningModule without pickling into hparams."""
    model.dpl_prompt_builder = builder
    model.prompt = static_prompt
    if builder is not None and builder.global_query is not None and static_prompt is None:
        model.prompt = builder.global_query
