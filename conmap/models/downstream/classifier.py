import datetime
import os
from argparse import ArgumentParser

import torch
from dateutil import tz
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import (EarlyStopping, LearningRateMonitor,
                                         ModelCheckpoint)
from pytorch_lightning.loggers import TensorBoardLogger

from conmap.datasets.classification_dataset import (CheXpertImageDataset,
                                                  COVIDXImageDataset,
                                                  NIHChestXray14ImageDataset,
                                                  RSNAImageDataset)
from conmap.datasets.data_module import DataModule
from conmap.datasets.transforms import DataTransforms, Moco2Transform
from conmap.models.conmap.module import ConMAP
from conmap.models.downstream.ssl_classifier import SSLFineTuner
from conmap.utils.dpl_downstream import configure_dpl_for_downstream
from conmap.utils.dpl_offset import add_dpl_offset_args

torch.autograd.set_detect_anomaly(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVEPATH = "/mnt/sdb/kxm"


def cli_main():
    parser = ArgumentParser("Finetuning of classifier task for CoMA")
    parser.add_argument("--ckpt_path", type=str,
                        default="/mnt/sdb/kxm/coma_ckpts/coma/full_coma/2026_05_31_12_34_06/epoch=28-step=45790.ckpt")
    parser.add_argument("--dataset", type=str,
                        default="chexpert",
                        help="chexpert, rsna, covidx or nih")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--experiment_name", type=str, default="full_coma")
    parser.add_argument("--data_pct", type=float, default=0.01)
    parser = add_dpl_offset_args(parser)
    parser = Trainer.add_argparse_args(parser)
    args = parser.parse_args()

    # set max epochs
    args.max_epochs = 50

    seed_everything(args.seed)

    if args.dataset == "chexpert":
        datamodule = DataModule(CheXpertImageDataset, None,
                                Moco2Transform, args.data_pct,
                                args.batch_size, args.num_workers,
                                downstream=True)
        num_classes = 5
        multilabel = True
    elif args.dataset == "rsna":
        datamodule = DataModule(RSNAImageDataset, None,
                                DataTransforms, args.data_pct,
                                args.batch_size, args.num_workers,
                                downstream=True)
        num_classes = 1
        multilabel = True
    elif args.dataset == "covidx":
        datamodule = DataModule(COVIDXImageDataset, None,
                                DataTransforms, args.data_pct,
                                args.batch_size, args.num_workers,
                                downstream=True)
        num_classes = 3
        multilabel = False
    elif args.dataset in ("nih", "nih14", "chestxray14"):
        datamodule = DataModule(NIHChestXray14ImageDataset, None,
                                DataTransforms, args.data_pct,
                                args.batch_size, args.num_workers,
                                downstream=True)
        num_classes = 14
        multilabel = True
    else:
        raise RuntimeError(f"no dataset called {args.dataset}")

    coma = ConMAP.load_from_checkpoint(args.ckpt_path, strict=False)
    dpl_builder = configure_dpl_for_downstream(coma, datamodule, args)

    args.model_name = coma.hparams.img_encoder
    args.backbone = coma.img_encoder_q
    args.prompt = coma.prompt_vector
    args.dpl_prompt_builder = dpl_builder
    args.in_features = args.backbone.feature_dim
    args.num_classes = num_classes
    args.multilabel = multilabel

    # Tag experiment name for shuffled trials
    if args.dpl_offset_mode == "shuffled":
        args.experiment_name = (
            f"{args.experiment_name}_dplshuf_t{args.dpl_shuffle_trial}"
        )

    # finetune
    model = SSLFineTuner(**args.__dict__)

    # get current time
    now = datetime.datetime.now(tz.tzlocal())
    extension = now.strftime("%Y_%m_%d_%H_%M_%S")
    ckpt_dir = f"{SAVEPATH}/coma_ckpts/coma2_classifier/{args.experiment_name}/{args.dataset}_{args.data_pct}/{extension}"
    os.makedirs(ckpt_dir, exist_ok=True)
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(monitor="val_loss", dirpath=ckpt_dir,
                        save_last=True, mode="min", save_top_k=1),
        EarlyStopping(monitor="val_loss", min_delta=0.,
                      patience=10, verbose=False, mode="min")
    ]

    # get current time
    now = datetime.datetime.now(tz.tzlocal())

    extension = now.strftime("%Y_%m_%d_%H_%M_%S")
    logger_dir = f"{SAVEPATH}/coma_data/coma2_classifier/{args.experiment_name}/{args.dataset}_{args.data_pct}"
    os.makedirs(logger_dir, exist_ok=True)
    tensorboard_logger = TensorBoardLogger(
        save_dir=logger_dir,
        name=f"{args.dataset}_{args.data_pct}_{args.experiment_name}_{extension}")
    trainer = Trainer.from_argparse_args(
        args,
        deterministic=True,
        callbacks=callbacks,
        logger=tensorboard_logger)

    model.training_steps = model.num_training_steps(trainer, datamodule)
    print(model.training_steps)
    trainer.fit(model, datamodule)
    trainer.test(model, datamodule, ckpt_path="best")


if __name__ == "__main__":
    cli_main()
