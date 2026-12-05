import datetime
import os
from argparse import ArgumentParser

import torch
from dateutil import tz
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from conmap.datasets.data_module import DataModule
from conmap.datasets.detection_dataset import (OBJCXRDetectionDataset,
                                             RSNADetectionDataset)
from conmap.datasets.transforms import DetectionDataTransforms
from conmap.models.backbones.detector_backbone import ResNetDetector
from conmap.models.backbones.transformer_seg import SETRModel
from conmap.models.conmap.module import ConMAP
from conmap.models.downstream.ssl_detector import SSLDetector
from conmap.utils.detector_callbacks import (PositiveMAPEarlyStopping,
                                           ZeroMAPFallbackCheckpoint)
from conmap.utils.dpl_downstream import configure_dpl_for_downstream
from conmap.utils.dpl_offset import add_dpl_offset_args

# torch.autograd.set_detect_anomaly(True)
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = True
# torch.backends.cuda.matmul.allow_tf32 = True
# # The flag below controls whether to allow TF32 on cuDNN. This flag defaults to True.
# torch.backends.cudnn.allow_tf32 = True
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVEPATH = "/mnt/sdb/kxm"

def cli_main():
    parser = ArgumentParser("Finetuning of object detection task for MGCA")
    parser.add_argument("--base_model", type=str, default="vit")
    parser.add_argument("--ckpt_path", type=str,
                        default="/mnt/sdb/kxm/coma_ckpts/coma/rewrite_ccd_prompt40/2026_06_23_00_22_55/epoch=28-step=45790.ckpt")
    parser.add_argument("--dataset", type=str,
                        default="rsna", help="rsna or object_cxr")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--experiment_name", type=str, default="test")
    parser.add_argument("--data_pct", type=float, default=0.01)
    parser = add_dpl_offset_args(parser)
    parser = Trainer.add_argparse_args(parser)
    args = parser.parse_args()

    # args.deterministic = True
    args.max_epochs = 100
    # args.accelerator = "gpu"
    args.gpus = 1

    seed_everything(args.seed)

    if args.dataset == "rsna":
        datamodule = DataModule(RSNADetectionDataset, None, DetectionDataTransforms,
                                args.data_pct, args.batch_size, args.num_workers,
                                downstream=True)
    elif args.dataset == "object_cxr":
        datamodule = DataModule(OBJCXRDetectionDataset, None, DetectionDataTransforms,
                                args.data_pct, args.batch_size, args.num_workers,
                                downstream=True)
    else:
        raise RuntimeError(f"{args.dataset} does not exist!")

    dpl_builder = None
    if args.base_model == "resnet_50":
        args.img_encoder = ResNetDetector("resnet_50")
        if args.ckpt_path:
            ckpt = torch.load(args.ckpt_path)
            ckpt_dict = dict()
            for k, v in ckpt["state_dict"].items():
                if k.startswith("img_encoder_q.model"):
                    new_k = ".".join(k.split(".")[2:])
                    ckpt_dict[new_k] = v

            args.img_encoder.model.load_state_dict(ckpt_dict)
            args.img_encoder.prompt = ckpt.prompt_vector

    elif args.base_model == "vit":
        coma = ConMAP.load_from_checkpoint(args.ckpt_path)
        args.img_encoder = coma.img_encoder_q.model
        args.img_encoder.prompt = getattr(coma, 'prompt_vector',
                                          getattr(coma, 'propompt_vector', None))
        dpl_builder = configure_dpl_for_downstream(coma, datamodule, args)
        args.img_encoder.dpl_prompt_builder = dpl_builder

    # Freeze encoder
    for param in args.img_encoder.parameters():
        param.requires_grad = False
        
    args.dpl_prompt_builder = dpl_builder
    if args.dpl_offset_mode == "shuffled":
        args.experiment_name = (
            f"{args.experiment_name}_dplshuf_t{args.dpl_shuffle_trial}"
        )

    model = SSLDetector(**args.__dict__)

    # get current time
    now = datetime.datetime.now(tz.tzlocal())
    extension = now.strftime("%Y_%m_%d_%H_%M_%S")
    ckpt_dir = f"{SAVEPATH}/coma_ckpts/coma2_detection/{args.experiment_name}/{args.dataset}_{args.data_pct}/{extension}"
    os.makedirs(ckpt_dir, exist_ok=True)
    early_stopping = PositiveMAPEarlyStopping(
        monitor="val_mAP", min_delta=0., patience=20, verbose=False, mode="max")
    map_checkpoint = ModelCheckpoint(
        monitor="val_mAP", dirpath=ckpt_dir,
        save_last=True, mode="max", save_top_k=1)
    loss_checkpoint = ModelCheckpoint(
        monitor="val_loss", dirpath=ckpt_dir,
        filename="loss-{epoch}-{val_loss:.4f}",
        save_last=False, mode="min", save_top_k=1)
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        map_checkpoint,
        loss_checkpoint,
        ZeroMAPFallbackCheckpoint(early_stopping, map_checkpoint, loss_checkpoint),
        early_stopping,
    ]
    logger_dir = f"{SAVEPATH}/coma_data/coma2_detection/{args.dataset}_{args.data_pct}/{args.experiment_name}"
    os.makedirs(logger_dir, exist_ok=True)
    tensorboard_logger = TensorBoardLogger(
        save_dir=logger_dir,
        name=f"{args.dataset}_{args.data_pct}_{args.experiment_name}_{extension}")
    trainer = Trainer.from_argparse_args(
        args=args,
        callbacks=callbacks,
        logger=tensorboard_logger
    )
    model.training_steps = model.num_training_steps(trainer, datamodule)
    print(model.training_steps)
    trainer.fit(model, datamodule=datamodule)
    trainer.test(model, datamodule=datamodule, ckpt_path="best")


if __name__ == "__main__":
    cli_main()
