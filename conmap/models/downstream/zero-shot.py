"""
Zero-shot downstream evaluation for CoMA.

Uses the pretrained global image-text alignment (GIA) space: encode images and
class text prompts, then predict via cosine similarity without any fine-tuning.

CheXpert 5x200 follows the MedTrim unified protocol: match image embeddings to
disease-specific text prompts and report Macro AUC / Macro F1 over the five
competition pathologies (no target-domain training or adaptation).
"""

import itertools
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Allow `python ./conmap/models/downstream/zero-shot.py` without PYTHONPATH
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from argparse import ArgumentParser
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from pytorch_lightning import seed_everything
from sklearn.metrics import f1_score, roc_auc_score
from torchmetrics import AUROC, Accuracy
from tqdm import tqdm

from conmap.constants import CHEXPERT_CLASS_PROMPTS, CHEXPERT_COMPETITION_TASKS, NIH_CLASS_NAMES, NIH_CLASS_PROMPTS
from conmap.datasets.classification_dataset import (
    CheXpert5x200ImageDataset,
    CheXpertImageDataset,
    COVIDXImageDataset,
    NIHChestXray14ImageDataset,
    RSNAImageDataset,
)
from conmap.datasets.data_module import DataModule
from conmap.datasets.transforms import DataTransforms, Moco2Transform
from conmap.models.conmap.module import ConMAP

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# MedTrim-style single prompt per disease (unified CheXpert 5x200 protocol).
MEDTRIM_CHEXPERT_PROMPT_TEMPLATE = "This is an X-Ray image of {}."

RSNA_CLASS_PROMPTS = {
    "positive": [
        "Patient has pneumonia.",
        "Findings are consistent with pneumonia.",
        "There is airspace opacity suggesting pneumonia.",
    ],
    "negative": [
        "No evidence of pneumonia.",
        "The lungs are clear without pneumonia.",
        "No focal consolidation to suggest pneumonia.",
    ],
}

COVIDX_CLASS_PROMPTS = {
    0: [
        "This is a normal chest x-ray.",
        "No finding. Lungs are clear.",
        "No pneumonia or covid-19 infection.",
    ],
    1: [
        "This chest x-ray shows bacterial pneumonia.",
        "Findings consistent with pneumonia.",
        "There is pulmonary opacity suggesting pneumonia.",
    ],
    2: [
        "This chest x-ray shows covid-19 pneumonia.",
        "Findings consistent with covid-19 infection.",
        "There is ground-glass opacity suggesting covid-19.",
    ],
}


def build_chexpert_prompts(
    class_prompts: Dict = CHEXPERT_CLASS_PROMPTS,
    class_names: Sequence[str] = CHEXPERT_COMPETITION_TASKS,
    max_prompts_per_class: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Expand structured CheXpert templates into radiology-style sentences."""
    import random

    rng = random.Random(seed)
    prompts = {}
    for class_name in class_names:
        templates = class_prompts[class_name]
        sentences = []
        for severity, subtype, location in itertools.product(
            templates["severity"], templates["subtype"], templates["location"]
        ):
            parts = [p.strip() for p in (severity, subtype, location) if p.strip()]
            if parts:
                sentences.append(" ".join(parts))
        if not sentences:
            sentences.append(class_name)
        if max_prompts_per_class is not None and len(sentences) > max_prompts_per_class:
            sentences = rng.sample(sentences, max_prompts_per_class)
        prompts[class_name] = sentences
    return prompts


def build_medtrim_chexpert_prompts(
    class_names: Sequence[str] = CHEXPERT_COMPETITION_TASKS,
    template: str = MEDTRIM_CHEXPERT_PROMPT_TEMPLATE,
) -> Dict[str, List[str]]:
    """Build MedTrim-style disease prompts: one sentence per class."""
    return {name: [template.format(name.lower())] for name in class_names}


def _tokenize_texts(text_encoder, texts: Sequence[str], device: torch.device):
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
def encode_texts(
    coma: ConMAP,
    texts: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    """Encode texts into normalized global embeddings (N, D)."""
    text_encoder = coma.text_encoder_q
    ids, attention_mask, token_type_ids = _tokenize_texts(
        text_encoder, texts, device
    )
    report_feat, _, _, _ = text_encoder(
        ids, attention_mask, token_type_ids
    )
    report_emb = text_encoder.global_embed(report_feat)
    return F.normalize(report_emb, p=2, dim=-1)


@torch.no_grad()
def encode_texts_clause_pooled(
    coma: ConMAP,
    texts: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    """Encode clauses and pool them with training-time clauses_attn_pool.

    Checkpoints trained with concept_decompose align images to *report-level*
    embeddings produced by decomposed_clause_merge / clauses_attn_pool. Raw CLS
    embeddings of short prompts sit outside that space and yield near-chance
    zero-shot scores; routing prompts through the same pool recovers alignment.
    """
    if len(texts) == 0:
        raise ValueError("texts must not be empty")
    text_encoder = coma.text_encoder_q
    ids, attention_mask, token_type_ids = _tokenize_texts(
        text_encoder, texts, device
    )
    clause_feat, _, _, sents = text_encoder(
        ids, attention_mask, token_type_ids
    )
    report_index = [0] * len(texts)
    report_feat, _, _, _ = coma.decomposed_clause_merge(
        clause_feat, sents, report_index
    )
    report_emb = text_encoder.global_embed(report_feat)
    return F.normalize(report_emb.squeeze(0), p=2, dim=0)


@torch.no_grad()
def encode_text_prompt_bank(
    coma: ConMAP,
    prompt_bank: Sequence[str],
    device: torch.device,
    use_clause_pool: bool = False,
) -> torch.Tensor:
    """Build a class prototype from prompt variants.

    If use_clause_pool is True (concept_decompose checkpoints), prompts are
    treated as clauses and pooled with clauses_attn_pool. Otherwise, average
    normalized CLS embeddings and re-normalize.
    """
    if len(prompt_bank) == 0:
        raise ValueError("prompt_bank must not be empty")
    if use_clause_pool:
        return encode_texts_clause_pooled(coma, prompt_bank, device)
    embs = encode_texts(coma, prompt_bank, device)
    mean_emb = embs.mean(dim=0)
    return F.normalize(mean_emb, p=2, dim=0)


@torch.no_grad()
def encode_images(coma: ConMAP, imgs: torch.Tensor) -> torch.Tensor:
    """Encode images into normalized global embeddings (B, D)."""
    img_feat, _, _ = coma._encode_images(imgs)
    img_emb = coma.img_encoder_q.global_embed(img_feat)
    return F.normalize(img_emb, p=2, dim=-1)


class CoMAZeroShotClassifier:
    """Build class text prototypes and score images via GIA cosine similarity."""

    def __init__(
        self,
        coma: ConMAP,
        dataset: str,
        temperature: Optional[float] = None,
        use_contrastive: bool = True,
        prompt_style: str = "gloria",
        use_clause_pool: Optional[bool] = None,
    ):
        self.coma = coma
        self.dataset = dataset
        self.device = next(coma.parameters()).device
        self.temperature = (
            temperature
            if temperature is not None
            else coma.hparams.gia_temperature
        )
        self.use_contrastive = use_contrastive
        self.prompt_style = prompt_style
        # Auto-enable clause pooling for concept_decompose checkpoints.
        if use_clause_pool is None:
            use_clause_pool = bool(
                getattr(coma.hparams, "concept_decompose", False)
            )
        self.use_clause_pool = use_clause_pool
        # CheXpert 5x200 is exclusive multiclass; other CheXpert eval is multilabel.
        self.multilabel = dataset in ("chexpert", "rsna", "nih", "nih14", "chestxray14")
        self.is_chexpert5x200 = dataset in ("chexpert5x200", "chexpert_5x200")
        self.class_names = self._build_class_names()
        self.pos_prototypes, self.neg_prototypes = self._build_prototypes()

    def _encode_prompt_bank(self, prompts: Sequence[str]) -> torch.Tensor:
        return encode_text_prompt_bank(
            self.coma,
            prompts,
            self.device,
            use_clause_pool=self.use_clause_pool,
        )

    def _build_class_names(self) -> List[str]:
        if self.dataset in ("chexpert", "chexpert5x200", "chexpert_5x200"):
            return list(CHEXPERT_COMPETITION_TASKS)
        if self.dataset == "rsna":
            return ["pneumonia"]
        if self.dataset == "covidx":
            return ["normal", "pneumonia", "covid-19"]
        if self.dataset in ("nih", "nih14", "chestxray14"):
            return list(NIH_CLASS_NAMES)
        raise ValueError(f"Unsupported dataset: {self.dataset}")

    def _chexpert_prompt_dict(self) -> Dict[str, List[str]]:
        if self.prompt_style == "medtrim":
            return build_medtrim_chexpert_prompts(self.class_names)
        if self.prompt_style == "gloria":
            # Clause pool has max_concepts slots; keep a small ensemble like GLoRIA.
            max_n = None
            if self.use_clause_pool:
                max_n = min(5, int(getattr(self.coma.hparams, "max_concepts", 40)))
            return build_chexpert_prompts(max_prompts_per_class=max_n)
        raise ValueError(
            f"Unsupported prompt_style: {self.prompt_style} "
            "(expected 'medtrim' or 'gloria')"
        )

    def _build_prototypes(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.dataset in ("chexpert", "chexpert5x200", "chexpert_5x200"):
            prompt_dict = self._chexpert_prompt_dict()
            pos = torch.stack(
                [
                    self._encode_prompt_bank(prompt_dict[name])
                    for name in self.class_names
                ],
                dim=0,
            )
            neg = None
            # MedTrim / 5x200 use max positive similarity only (no neg prompts).
            if self.use_contrastive and not self.is_chexpert5x200:
                neg_prompts = {
                    name: [
                        f"No {name.lower()}.",
                        f"No evidence of {name.lower()}.",
                    ]
                    for name in self.class_names
                }
                neg = torch.stack(
                    [
                        self._encode_prompt_bank(neg_prompts[name])
                        for name in self.class_names
                    ],
                    dim=0,
                )
            return pos, neg

        if self.dataset == "rsna":
            pos = self._encode_prompt_bank(RSNA_CLASS_PROMPTS["positive"]).unsqueeze(0)
            neg = self._encode_prompt_bank(RSNA_CLASS_PROMPTS["negative"]).unsqueeze(0)
            return pos, neg

        if self.dataset == "covidx":
            pos = torch.stack(
                [
                    self._encode_prompt_bank(COVIDX_CLASS_PROMPTS[idx])
                    for idx in range(len(self.class_names))
                ],
                dim=0,
            )
            return pos, None

        if self.dataset in ("nih", "nih14", "chestxray14"):
            pos = torch.stack(
                [
                    self._encode_prompt_bank(NIH_CLASS_PROMPTS[name])
                    for name in self.class_names
                ],
                dim=0,
            )
            neg = None
            if self.use_contrastive:
                neg_prompts = {
                    name: [
                        f"No {name.replace('_', ' ').lower()}.",
                        f"No evidence of {name.replace('_', ' ').lower()}.",
                    ]
                    for name in self.class_names
                }
                neg = torch.stack(
                    [
                        self._encode_prompt_bank(neg_prompts[name])
                        for name in self.class_names
                    ],
                    dim=0,
                )
            return pos, neg

        raise ValueError(f"Unsupported dataset: {self.dataset}")

    @torch.no_grad()
    def predict_logits(self, imgs: torch.Tensor) -> torch.Tensor:
        img_emb = encode_images(self.coma, imgs)
        pos_sim = img_emb @ self.pos_prototypes.t()
        if self.neg_prototypes is not None:
            neg_sim = img_emb @ self.neg_prototypes.t()
            logits = (pos_sim - neg_sim) / self.temperature
        else:
            logits = pos_sim / self.temperature
        return logits


def _evaluate_chexpert5x200(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_names: Sequence[str],
    split: str = "test",
) -> Dict[str, float]:
    """Macro AUC / Macro F1 for exclusive 5-class CheXpert 5x200 (MedTrim)."""
    if labels.dim() > 1:
        labels = labels.squeeze(-1)
    y_true = labels.long().numpy()
    probs = F.softmax(logits, dim=-1).numpy()
    y_pred = probs.argmax(axis=1)
    num_classes = logits.size(-1)

    macro_auc = roc_auc_score(
        y_true, probs, multi_class="ovr", average="macro", labels=list(range(num_classes))
    )
    macro_f1 = f1_score(
        y_true, y_pred, average="macro", labels=list(range(num_classes)), zero_division=0
    )
    acc = (y_pred == y_true).mean()

    metrics = {
        f"{split}_macro_auc": float(macro_auc),
        f"{split}_macro_f1": float(macro_f1),
        f"{split}_acc": float(acc),
    }
    # Per-class one-vs-rest AUC / F1 for debugging tables.
    y_true_oh = np.eye(num_classes, dtype=np.int64)[y_true]
    for i, name in enumerate(class_names):
        key = name.lower().replace(" ", "_")
        metrics[f"{split}_{key}_auc"] = float(
            roc_auc_score(y_true_oh[:, i], probs[:, i])
        )
        metrics[f"{split}_{key}_f1"] = float(
            f1_score(y_true == i, y_pred == i, zero_division=0)
        )
    return metrics


@torch.no_grad()
def evaluate_zero_shot(
    classifier: CoMAZeroShotClassifier,
    dataloader,
    split: str = "test",
) -> Dict[str, float]:
    """Run zero-shot evaluation on a dataloader and return metrics."""
    all_logits = []
    all_labels = []

    classifier.coma.eval()
    for batch in tqdm(dataloader, desc=f"zero-shot/{split}"):
        imgs, labels = batch
        imgs = imgs.to(classifier.device)
        logits = classifier.predict_logits(imgs)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)

    if classifier.is_chexpert5x200:
        return _evaluate_chexpert5x200(
            logits, labels, classifier.class_names, split=split
        )

    if classifier.multilabel:
        num_classes = logits.size(-1)
        if num_classes == 1:
            metric = AUROC(task="binary", num_classes=1)
            probs = torch.sigmoid(logits.squeeze(-1))
            score = metric(probs, labels.squeeze(-1).long())
            return {f"{split}_auc": score.item()}
        metric = AUROC(task="multilabel", num_labels=num_classes, num_classes=num_classes)
        probs = torch.sigmoid(logits)
        score = metric(probs, labels.long())
        return {f"{split}_auc": score.item()}

    metric = Accuracy(task="multiclass", num_classes=logits.size(-1), top_k=1)
    preds = F.softmax(logits, dim=-1)
    if labels.dim() > 1:
        labels = labels.squeeze(-1)
    score = metric(preds, labels.long())
    return {f"{split}_acc": score.item()}


def build_datamodule(args):
    if args.dataset == "chexpert":
        return DataModule(
            CheXpertImageDataset,
            None,
            Moco2Transform,
            args.data_pct,
            args.batch_size,
            args.num_workers,
            downstream=True,
        )
    if args.dataset in ("chexpert5x200", "chexpert_5x200"):
        return DataModule(
            CheXpert5x200ImageDataset,
            None,
            Moco2Transform,
            args.data_pct,
            args.batch_size,
            args.num_workers,
            downstream=True,
        )
    if args.dataset == "rsna":
        return DataModule(
            RSNAImageDataset,
            None,
            DataTransforms,
            args.data_pct,
            args.batch_size,
            args.num_workers,
            downstream=True,
        )
    if args.dataset == "covidx":
        return DataModule(
            COVIDXImageDataset,
            None,
            DataTransforms,
            args.data_pct,
            args.batch_size,
            args.num_workers,
            downstream=True,
        )
    if args.dataset in ("nih", "nih14", "chestxray14"):
        return DataModule(
            NIHChestXray14ImageDataset,
            None,
            DataTransforms,
            args.data_pct,
            args.batch_size,
            args.num_workers,
            downstream=True,
        )
    raise ValueError(f"Unsupported dataset: {args.dataset}")


def cli_main():
    parser = ArgumentParser("Zero-shot evaluation for CoMA downstream classification")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="/mnt/sdb/kxm/coma_ckpts/coma/full_coma/2026_05_31_12_34_06/epoch=28-step=45790.ckpt",
        # default="/mnt/C/kxm/coma_ckpts/coma/baseline/2026_06_02_11_25_27/epoch=16-step=53668.ckpt",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="chexpert5x200",
        help="chexpert5x200, chexpert, rsna, covidx or nih",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--data_pct", type=float, default=1.0)
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "valid", "test"],
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Similarity temperature; defaults to checkpoint gia_temperature",
    )
    parser.add_argument(
        "--no_contrastive",
        action="store_true",
        help="Disable positive-negative contrastive scoring for CheXpert",
    )
    parser.add_argument(
        "--prompt_style",
        type=str,
        default=None,
        choices=["medtrim", "gloria"],
        help="CheXpert prompts: medtrim (default for 5x200) or gloria (default for chexpert)",
    )
    parser.add_argument(
        "--clause_pool",
        dest="use_clause_pool",
        action="store_true",
        default=None,
        help="Force clauses_attn_pool text encoding (for concept_decompose ckpts)",
    )
    parser.add_argument(
        "--no_clause_pool",
        dest="use_clause_pool",
        action="store_false",
        help="Disable clause pooling even if concept_decompose=True",
    )
    args = parser.parse_args()

    is_5x200 = args.dataset in ("chexpert5x200", "chexpert_5x200")
    # MedTrim 5x200: max positive similarity only. Other CheXpert keeps contrastive
    # unless --no_contrastive is set.
    use_contrastive = False if is_5x200 else (not args.no_contrastive)
    prompt_style = args.prompt_style or ("medtrim" if is_5x200 else "gloria")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datamodule = build_datamodule(args)
    coma = ConMAP.load_from_checkpoint(args.ckpt_path, strict=False)
    coma.to(device)
    coma.eval()
    for param in coma.parameters():
        param.requires_grad = False

    classifier = CoMAZeroShotClassifier(
        coma=coma,
        dataset=args.dataset,
        temperature=args.temperature,
        use_contrastive=use_contrastive,
        prompt_style=prompt_style,
        use_clause_pool=args.use_clause_pool,
    )

    if args.split == "train":
        dataloader = datamodule.train_dataloader()
    elif args.split == "valid":
        dataloader = datamodule.val_dataloader()
    else:
        dataloader = datamodule.test_dataloader()

    print(
        f"dataset={args.dataset} prompt_style={prompt_style} "
        f"use_contrastive={use_contrastive} use_clause_pool={classifier.use_clause_pool} "
        f"rewrite={getattr(coma.hparams, 'rewrite', False)} "
        f"concept_decompose={getattr(coma.hparams, 'concept_decompose', False)} "
        f"n={len(dataloader.dataset)}"
    )
    metrics = evaluate_zero_shot(classifier, dataloader, split=args.split)
    for name, value in metrics.items():
        # Report Macro AUC / F1 as percentages to match paper tables.
        if name.endswith(("_macro_auc", "_macro_f1", "_auc", "_f1", "_acc")):
            print(f"{name}: {value * 100:.1f} ({value:.4f})")
        else:
            print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    cli_main()
