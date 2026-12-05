# from MGCA
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.utilities.distributed import rank_zero_info
from torch.utils.data import DataLoader

# PL 1.5.x + Python 3.11+: setup(stage=TrainerFn.FITTING) builds attrs like
# "_has_setup_TrainerFn.FITTING" instead of "_has_setup_fit".
_PL311_STAGE_ATTRS = tuple(
    f"_has_{hook}_TrainerFn.{stage}"
    for hook in ("setup", "teardown")
    for stage in ("FITTING", "VALIDATING", "TESTING", "PREDICTING", "TUNING")
)

class DataModule(pl.LightningDataModule):
    def __init__(self, dataset, collate_fn, transforms, data_pct, batch_size, num_workers,
                 rewrite=False, concept_decompose=False, text_split_mode="period", crop_size=224,
                 downstream=False, return_index=False):
        super().__init__()
        for attr in _PL311_STAGE_ATTRS:
            setattr(self, attr, False)

        self.dataset = dataset
        self.collate_fn = collate_fn
        self.transforms = transforms
        self.data_pct = data_pct
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.rewrite = rewrite
        self.concept_decompose = concept_decompose
        self.text_split_mode = text_split_mode
        self.crop_size = crop_size
        self.drop_last = downstream
        # When True, wrap datasets so batches carry stable sample indices
        # (needed for shuffled DPL donor lookup across epochs).
        self.return_index = return_index

    def _build_dataset(self, split, transform):
        # Seed so subset sampling matches DPL offset caches (make_eval_dataset).
        rng_state = np.random.get_state()
        np.random.seed(42)
        try:
            return self.dataset(
                split=split, transform=transform,
                data_pct=self.data_pct, rewrite=self.rewrite,
                concept_decompose=self.concept_decompose,
                text_split_mode=self.text_split_mode)
        finally:
            np.random.set_state(rng_state)

    def _maybe_index(self, dataset):
        if not self.return_index:
            return dataset
        from conmap.utils.dpl_offset import IndexedDataset
        return IndexedDataset(dataset)

    def train_dataloader(self):
        if self.transforms:
            transform = self.transforms(True, self.crop_size)
        else:
            transform = None

        dataset = self._build_dataset("train", transform)
        dataset = self._maybe_index(dataset)

        rank_zero_info(
            f"Train dataset size: {len(dataset)}, rewrite={self.rewrite}, "
            f"text_split_mode={self.text_split_mode}"
        )
        loader_kw = dict(
            pin_memory=True,
            drop_last=self.drop_last,
            shuffle=True,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )
        if self.num_workers > 0:
            loader_kw["persistent_workers"] = True
            loader_kw["prefetch_factor"] = 4
        return DataLoader(dataset, **loader_kw)

    def val_dataloader(self):
        if self.transforms:
            transform = self.transforms(False, self.crop_size)
        else:
            transform = None
        dataset = self._build_dataset("valid", transform)
        dataset = self._maybe_index(dataset)
        loader_kw = dict(
            pin_memory=True,
            drop_last=self.drop_last,
            shuffle=False,
            collate_fn=self.collate_fn,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )
        if self.num_workers > 0:
            loader_kw["persistent_workers"] = True
            loader_kw["prefetch_factor"] = 4
        return DataLoader(dataset, **loader_kw)

    def test_dataloader(self):
        if self.transforms:
            transform = self.transforms(False, self.crop_size)
        else:
            transform = None
        dataset = self._build_dataset("test", transform)
        dataset = self._maybe_index(dataset)
        loader_kw = dict(
            pin_memory=True,
            shuffle=False,
            collate_fn=self.collate_fn,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )
        if self.num_workers > 0:
            loader_kw["persistent_workers"] = True
            loader_kw["prefetch_factor"] = 4
        return DataLoader(dataset, **loader_kw)
