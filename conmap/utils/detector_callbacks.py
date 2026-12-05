from typing import Optional, Tuple

import torch
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from pytorch_lightning.utilities import rank_zero_info


class PositiveMAPEarlyStopping(EarlyStopping):
    """Stop on val_mAP only after a positive mAP has been seen at least once.

  While val_mAP <= ``min_map`` (0 or torchmetrics placeholder -1), patience is not
  consumed and training continues until ``max_epochs``. After the first
  val_mAP > ``min_map``, standard max-mode patience applies to positive scores only.
    """

    def __init__(self, min_map: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.min_map = min_map
        self.saw_positive_map = False

    def _evaluate_stopping_criteria(self, current: torch.Tensor) -> Tuple[bool, Optional[str]]:
        if self.check_finite and not torch.isfinite(current):
            return super()._evaluate_stopping_criteria(current)

        current = current.squeeze()
        if current.item() <= self.min_map:
            return False, (
                f"Metric {self.monitor} = {current.item():.4f} <= {self.min_map}; "
                "waiting for a positive mAP before early stopping."
                if self.verbose else None
            )

        if not self.saw_positive_map:
            self.saw_positive_map = True
            self.best_score = current.detach().clone()
            self.wait_count = 0
            return False, self._improvement_message(current)

        return super()._evaluate_stopping_criteria(current)


class ZeroMAPFallbackCheckpoint(Callback):
    """When val_mAP never exceeds ``min_map``, use the min val_loss checkpoint as best."""

    def __init__(
        self,
        early_stopping: PositiveMAPEarlyStopping,
        map_checkpoint: ModelCheckpoint,
        loss_checkpoint: ModelCheckpoint,
    ):
        self.early_stopping = early_stopping
        self.map_checkpoint = map_checkpoint
        self.loss_checkpoint = loss_checkpoint

    def on_train_end(self, trainer, pl_module):
        if self.early_stopping.saw_positive_map:
            return

        fallback_path = self.loss_checkpoint.best_model_path
        if not fallback_path:
            rank_zero_info(
                "val_mAP never exceeded 0 and no val_loss checkpoint was saved; "
                "keeping the val_mAP checkpoint."
            )
            return

        self.map_checkpoint.best_model_path = fallback_path
        self.map_checkpoint.best_model_score = self.loss_checkpoint.best_model_score
        self.map_checkpoint.best_k_models = {
            fallback_path: self.loss_checkpoint.best_model_score
        }
        rank_zero_info(
            f"val_mAP never exceeded 0; using min val_loss checkpoint: {fallback_path}"
        )
