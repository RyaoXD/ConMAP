# ConMAP

Official PyTorch implementation of **ConMAP: Concept-Guided Multi-Granularity Alignment with Dynamic Prompts for Medical Vision-Language Pre-training**, accepted at AAAI 2027.

> Xiangmin Kong, Xibin Jia, Shaowu Xu, Dawei Yang, Luo Wang, Jiahui Jiang, Zhenghan Yang

Code: https://github.com/RyaoXD/ConMAP

Paper: [paper/ConMAP_CameraReady.pdf](paper/ConMAP_CameraReady.pdf) · Appendix: [paper/appendix.pdf](paper/appendix.pdf)

<p align="center">
  <img src="paper/figs/frame.png" width="100%" alt="ConMAP framework overview"/>
</p>

ConMAP is a medical vision–language pre-training (MedVLP) framework that introduces medical concepts as a shared intermediate layer between radiographs and radiology reports:

- **Concept Clause Decomposition (CCD)** — convert free-text reports into semantically complete concept clauses
- **Dynamic Prompt Learning (DPL)** — combine shared concept prompts with image-conditioned offsets, \(Q_i = Q_g + \Delta Q_i\)
- **Concept-Guided Multi-Granularity Alignment (CMGA)**
  - **Global Image-Report Alignment (GIRA)** — image–report contrastive alignment
  - **Local Patch-Clause Alignment (LPCA)** — cross-attention between image patches and concept clauses
  - **Global Instance-level Prototype Alignment (GIPA)** — cross-modal instance prototypes with Sinkhorn assignments
  - **Local Concept-level Prototype Alignment (LCPA)** — concept prototypes shared by dynamic queries and concept clauses

## Requirements

```bash
conda create -n conmap python=3.11 -y
conda activate conmap
# Install a CUDA-compatible torch / torchvision build first, then:
pip install -r requirements.txt
pip install -e .
```

Place [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) under `model_files/Bio_ClinicalBERT/`. The ImageNet-pretrained ViT-B/16 checkpoint is downloaded to `model_files/ViT-B_16.npz` on the first run.

## Datasets

| Dataset | Usage | Download |
| --- | --- | --- |
| [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) | Pre-training | PhysioNet (credentialed access) |
| [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) | Classification / zero-shot | Stanford ML Group |
| [RSNA Pneumonia](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) | Classification / segmentation / detection | Kaggle |
| [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) | Classification | NIH |
| [SIIM-ACR Pneumothorax](https://www.kaggle.com/c/siim-acr-pneumothorax-segmentation) | Segmentation | Kaggle |
| [COVIDx CXR-4](https://www.kaggle.com/datasets/andyczhao/covidx-cxr2) | Classification | Kaggle |
| [Object-CXR](https://academictorrents.com/details/fdc91f11d7010f7259a05403fc9d00079a09f5d5) | Detection | Academic Torrents |
| [CheXlocalize](https://aimi.stanford.edu/datasets/chexlocalize) | Zero-shot localization | Stanford AIMI |

Set the dataset root in `conmap/constants.py` (`DATA_BASE_DIR`), then preprocess:

```bash
bash preprocess.sh
```

Concept Clause Decomposition is an offline preprocessing step. See `conmap/preprocess/mimic_cxr_rewritereport.py`.

## Pre-training

Paper setting (CCD + DPL + CMGA). Loss temperatures follow the paper defaults (`GIRA 0.1`, `LPCA 0.07`, `GIPA/LCPA 0.2`).

```bash
CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py \
  --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 \
  --rewrite --concept_decompose --max_concepts 40 \
  --static_prompt --dynamic_prompt --vector_length 40 \
  --freeze_prototypes_epochs 5 \
  --instance_prototype random --concept_prototype random \
  --num_instance_prototypes 500 --num_concept_prototypes 500 \
  --prototype_orth --experiment_name full_conmap
```

`run_pretrain.sh` lists this setting together with ablation variants. Add `--cpa_argmax_match` to use the bidirectional nearest-neighbor matching in LCPA.

## Downstream Evaluation

Pass the pre-trained checkpoint with `--ckpt_path`.

```bash
# Classification (CheXpert / RSNA / COVIDx / NIH), 1%, 10%, or 100% labels
python ./conmap/models/downstream/classifier.py --gpus 1 \
  --ckpt_path /path/to/conmap.ckpt --dataset chexpert --data_pct 0.01 --learning_rate 5e-4

# Semantic segmentation (RSNA / SIIM)
python ./conmap/models/downstream/segmenter.py --gpus 1 \
  --ckpt_path /path/to/conmap.ckpt --dataset siim --data_pct 0.01 --learning_rate 5e-4

# Object detection (RSNA / Object-CXR)
python ./conmap/models/downstream/detector.py --gpus 1 \
  --ckpt_path /path/to/conmap.ckpt --dataset rsna --data_pct 0.01 --learning_rate 2e-4 --batch_size 8
```

The label-ratio sweeps used in the paper are listed in `run_downstream_classifier.sh`, `run_downstream_segmenter.sh`, and `run_downstream_detector.sh`.

Zero-shot pathology recognition on CheXpert 5×200:

```bash
python ./conmap/models/downstream/zero-shot.py \
  --ckpt_path /path/to/conmap.ckpt --dataset chexpert5x200
```

Zero-shot pathology localization on CheXlocalize:

```bash
python ./conmap/models/downstream/zero_shot_localize.py \
  --ckpt_path /path/to/conmap.ckpt --split test
```

## Acknowledgements

This implementation builds on the medical VLP community (e.g., ConVIRT, GLoRIA, MGCA, MedKLIP). Please obtain datasets from their original providers under the corresponding licenses and data-use agreements.
