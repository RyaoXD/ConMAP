import datetime
import os
import sys
import warnings

from argparse import ArgumentParser
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
from dateutil import tz
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import (EarlyStopping, LearningRateMonitor,
                                         ModelCheckpoint)
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins import DDPPlugin
from pytorch_lightning.utilities.distributed import rank_zero_info
from conmap.datasets.data_module import DataModule
from conmap.datasets.pretrain_dataset import (MultimodalPretrainingDataset,
                                            multimodal_collate_fn)
from conmap.datasets.transforms import DataTransforms

from conmap.models.conmap.module import ConMAP


def _setup_5090_ddp_env():
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    os.environ.setdefault("NCCL_SHM_DISABLE", "1")
    os.environ.setdefault("NCCL_ALGO", "Ring")


_setup_5090_ddp_env()

warnings.filterwarnings(
    "ignore",
    message="No device id is provided via `init_process_group` or `barrier`",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message="The dataloader, .* does not have many workers",
    category=UserWarning,
    module="pytorch_lightning.trainer.data_loading",
)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVEPATH = "/mnt/sdb/kxm"

_PRECISION_MAP = {"16": 16, "32": 32, "64": 64, "bf16": "bf16"}


def _trainer_precision(mixed_precision):
    key = str(mixed_precision)
    if key not in _PRECISION_MAP:
        raise ValueError(
            f"Unsupported mixed_precision={mixed_precision!r}, "
            f"choose from {list(_PRECISION_MAP)}"
        )
    return _PRECISION_MAP[key]


def _resolve_run_id(multi_gpu: bool, run_id: str | None) -> str:
    """多卡时 run_id 必须由启动脚本传入（同一 argv 传给所有子进程），避免各进程各自 datetime。"""
    if run_id:
        return run_id
    if multi_gpu:
        raise ValueError(
            "多卡训练必须指定 --run_id（例如 run_pretrain.sh 中的 "
            "RUN_ID=$(date +%Y_%m_%d_%H_%M_%S)）。"
            "不要在 Python 里各进程各自生成时间戳。"
        )
    return datetime.datetime.now(tz.tzlocal()).strftime("%Y_%m_%d_%H_%M_%S")


def _is_rank_zero() -> bool:
    """Lightning DDP 子进程会设置 LOCAL_RANK；默认 0 表示单卡或主进程。"""
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


def _coma_init_kwargs(args) -> dict:
    """只传 CoMA 模型参数，避免 strategy=DDPPlugin 等 Trainer 对象进入 checkpoint。"""
    parser = ArgumentParser()
    parser = ConMAP.add_model_specific_args(parser)
    model_keys = {
        action.dest for action in parser._actions
        if action.dest not in (None, "help")
    }
    return {k: getattr(args, k) for k in model_keys if hasattr(args, k)}


def main():
    parser = ArgumentParser()
    parser = Trainer.add_argparse_args(parser)
    parser = ConMAP.add_model_specific_args(parser)
    parser.add_argument(
        "--run_id",
        type=str,
        default=None,
        help="本次运行的 ckpt/log 子目录名；多卡时由启动脚本统一生成并传入",
    )
    args = parser.parse_args()

    args.deterministic = True
    args.max_epochs = 50
    if args.gpus is None:
        args.gpus = 2 if torch.cuda.device_count() >= 2 else (1 if torch.cuda.is_available() else 0)

    if args.experiment_name == "test":
        args.gpus = min(2, torch.cuda.device_count())
        args.batch_size = 16
        args.freeze_prototypes_epochs = 5
        args.instance_prototype = "random"
        args.num_instance_prototypes = 500

    multi_gpu = args.gpus is not None and int(args.gpus) > 1
    if multi_gpu:
        if args.num_workers <= 0:
            args.num_workers = 8
        else:
            args.num_workers = min(args.num_workers, 8)
        # PL 1.5：strategy 指定 DDP；devices/gpus 仍由 --gpus 控制
        args.accelerator = "gpu"
        args.strategy = DDPPlugin(find_unused_parameters=True)

    if not multi_gpu:
        torch.autograd.set_detect_anomaly(True)

    seed_everything(args.seed)

    extension = _resolve_run_id(multi_gpu, args.run_id)
    ckpt_dir = os.path.join(
        BASE_DIR, f"{SAVEPATH}/conmap_ckpts/conmap/{args.experiment_name}/{extension}")
    logger_dir = os.path.join(
        BASE_DIR, f"{SAVEPATH}/conmap_data/conmap/{args.experiment_name}")

    # 仅 rank 0 建目录 / 写 log；PL 的 checkpoint 也只在 rank 0 保存
    if _is_rank_zero():
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(logger_dir, exist_ok=True)

    rank_zero_info(
        f"ConMAP pretrain: gpus={args.gpus}, strategy={args.strategy}, "
        f"precision={args.mixed_precision}, batch_size={args.batch_size}, "
        f"num_workers={args.num_workers}, experiment={args.experiment_name}, "
        f"run_id={extension}"
    )
    rank_zero_info(f"ckpt_dir={ckpt_dir}, logger_dir={logger_dir}/{extension}")

    datamodule = DataModule(
        MultimodalPretrainingDataset, multimodal_collate_fn,
        DataTransforms, args.data_pct, args.batch_size, args.num_workers,
        args.rewrite, args.concept_decompose, args.text_split_mode,
    )
    model = ConMAP(**_coma_init_kwargs(args))

    checkpoint_callback = ModelCheckpoint(
        monitor="val/loss", dirpath=ckpt_dir,
        save_last=True, mode="min", save_top_k=2,
    )
    callbacks = [
        TQDMProgressBar(refresh_rate=1),
        checkpoint_callback,
        EarlyStopping(monitor="val/loss", min_delta=0., patience=5, verbose=False, mode="min"),
    ]
    logger = TensorBoardLogger(
        save_dir=logger_dir,
        name=f"{args.experiment_name}_{extension}") if _is_rank_zero() else False
    if logger is not False:
        callbacks.insert(1, LearningRateMonitor(logging_interval="step"))

    trainer_kwargs = dict(
        callbacks=callbacks,
        logger=logger,
        precision=_trainer_precision(args.mixed_precision),
        enable_progress_bar=_is_rank_zero(),
        log_every_n_steps=10,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        replace_sampler_ddp=True,
    )
    if multi_gpu and getattr(args, "limit_val_batches", 1.0) == 1.0:
        trainer_kwargs["limit_val_batches"] = 0.25

    trainer = Trainer.from_argparse_args(args=args, **trainer_kwargs)

    model.training_steps = model.num_training_steps(trainer, datamodule)
    rank_zero_info(f"Estimated training steps per epoch: {model.training_steps}")
    rank_zero_info("Starting trainer.fit()...")
    trainer.fit(model, datamodule=datamodule, ckpt_path=args.ckpt_path)

    if _is_rank_zero():
        best_ckpt_path = os.path.join(ckpt_dir, "best_ckpts.yaml")
        checkpoint_callback.to_yaml(filepath=best_ckpt_path)
        rank_zero_info(f"Saved checkpoint index to {best_ckpt_path}")


if __name__ == "__main__":
    main()
