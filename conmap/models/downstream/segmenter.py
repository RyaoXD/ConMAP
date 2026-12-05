import datetime
import os
from argparse import ArgumentParser

import segmentation_models_pytorch as smp
import torch
from dateutil import tz
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import (EarlyStopping, LearningRateMonitor,
                                         ModelCheckpoint)
from pytorch_lightning.loggers import TensorBoardLogger

from conmap.datasets.data_module import DataModule
from conmap.datasets.segmentation_dataset import (RSNASegmentDataset,
                                                SIIMImageDataset)
from conmap.models.backbones.transformer_seg import SETRModel
from conmap.models.conmap.module import ConMAP
from conmap.models.downstream.ssl_segmenter import SSLSegmenter
from conmap.utils.dpl_downstream import configure_dpl_for_downstream
from conmap.utils.dpl_offset import add_dpl_offset_args

torch.autograd.set_detect_anomaly(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVEPATH = "/mnt/sdb/kxm"


def cli_main():
    parser = ArgumentParser("Finetuning of semantic segmentation task for CoMA")
    parser.add_argument("--base_model", type=str,
                        default="vit", help="resnet50 or vit")
    parser.add_argument("--ckpt_path", type=str,
                        default="/mnt/E/code/CoMA/data/ckpts/CoMA/coma_baseline/2025_12_25_16_52_05/epoch=17-step=56825.ckpt")
    parser.add_argument("--dataset", type=str,
                        default="siim", help="rsna or siim")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Unset values follow the paper: SIIM 8/16/32, RSNA 16")
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--experiment_name", type=str, default="coma_baseline")
    parser.add_argument("--data_pct", type=float, default=0.01)
    parser = add_dpl_offset_args(parser)
    parser = Trainer.add_argparse_args(parser)
    args = parser.parse_args()

    args.max_epochs = 50
    if args.batch_size is None:
        if args.dataset == "siim":
            if args.data_pct < 0.05:
                args.batch_size = 8
            elif args.data_pct < 0.5:
                args.batch_size = 16
            else:
                args.batch_size = 32
        else:
            args.batch_size = 16

    seed_everything(args.seed)

    if args.dataset == "siim":
        datamodule = DataModule(SIIMImageDataset, None,
                                None, args.data_pct,
                                args.batch_size, args.num_workers,
                                downstream=True)
    elif args.dataset == "rsna":
        datamodule = DataModule(RSNASegmentDataset, None,
                                None, args.data_pct,
                                args.batch_size, args.num_workers,
                                downstream=True)
    else:
        raise RuntimeError(f"no dataset called {args.dataset}")

    coma = ConMAP.load_from_checkpoint(args.ckpt_path)
    encoder = coma.img_encoder_q.model
    dpl_builder = configure_dpl_for_downstream(coma, datamodule, args)

    if args.base_model == "vit":
        args.seg_model = SETRModel(
            patch_size=(16, 16),
            in_channels=3,
            out_channels=1,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            decode_features=[512, 256, 128, 64]
        )
        encoder.prompt = coma.prompt_vector
        encoder.dpl_prompt_builder = dpl_builder
        args.seg_model.encoder_2d.bert_model = encoder

        for param in args.seg_model.encoder_2d.bert_model.parameters():
            param.requires_grad = False

    elif args.base_model == "resnet50":
        args.seg_model = smp.Unet(
            args.base_model, encoder_weights=None, activation=None)

        if args.ckpt_path:
            ckpt = torch.load(args.ckpt_path)
            ckpt_dict = dict()
            for k, v in ckpt["state_dict"].items():
                if k.startswith("img_encoder_q.model"):
                    new_k = ".".join(k.split(".")[2:])
                    new_k = new_k.replace("blocks", "layer")
                    ckpt_dict[new_k] = v

            ckpt_dict["fc.bias"] = None
            ckpt_dict["fc.weight"] = None

            args.seg_model.encoder.load_state_dict(ckpt_dict)
            # encoder.prompt = coma.prompt_vector
            encoder.prompt = getattr(coma, 'prompt_vector',
                                    getattr(coma, 'propompt_vector', None))
            for param in args.seg_model.encoder.parameters():
                param.requires_grad = False

    if args.dpl_offset_mode == "shuffled":
        args.experiment_name = (
            f"{args.experiment_name}_dplshuf_t{args.dpl_shuffle_trial}"
        )

    model = SSLSegmenter(**args.__dict__)

    # get current time
    now = datetime.datetime.now(tz.tzlocal())
    extension = now.strftime("%Y_%m_%d_%H_%M_%S")
    ckpt_dir = f"{SAVEPATH}/coma_ckpts/coma2_segmentation/{args.experiment_name}/{args.dataset}_{args.data_pct}/{extension}"
    os.makedirs(ckpt_dir, exist_ok=True)
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(monitor="val_dice", dirpath=ckpt_dir,
                        save_last=True, mode="max", save_top_k=1),
        EarlyStopping(monitor="val_dice", min_delta=0.,
                      patience=10, verbose=False, mode="max")
    ]
    logger_dir = f"{SAVEPATH}/coma_data/coma2_segmentation/{args.dataset}_{args.data_pct}/{args.experiment_name}"
    os.makedirs(logger_dir, exist_ok=True)
    tensorboard_logger = TensorBoardLogger(
        save_dir=logger_dir,
        name=f"{args.dataset}_{args.data_pct}_{args.experiment_name}_{extension}")
    trainer = Trainer.from_argparse_args(
        args=args,
        callbacks=callbacks,
        logger=tensorboard_logger)

    model.training_steps = model.num_training_steps(trainer, datamodule)
    print(model.training_steps)
    trainer.fit(model, datamodule=datamodule)
    trainer.test(model, datamodule=datamodule, ckpt_path='best')


if __name__ == "__main__":
    cli_main()
