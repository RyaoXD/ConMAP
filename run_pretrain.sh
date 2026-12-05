#!/usr/bin/env bash
# 双卡预训练（可选加载本地 DDP/NCCL 环境脚本）
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
# Local-only machine tweaks (ignored by git); safe to skip on other hosts.
if [[ -f scripts/ddp_env.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/ddp_env.sh
fi

RUN_ID=$(date +%Y_%m_%d_%H_%M_%S)

# baseline
CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --freeze_prototypes_epochs 5 --instance_prototype random --num_instance_prototypes 500 --experiment_name baseline_v2
# # rewrite
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --freeze_prototypes_epochs 5 --instance_prototype random --num_instance_prototypes 500 --experiment_name baselinev2+rewrite
# # rewrite_ccd
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --freeze_prototypes_epochs 5 --instance_prototype random --num_instance_prototypes 500 --experiment_name baselinev2+rewrite+ccd
# # ccd
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --concept_decompose --max_concepts 40 --freeze_prototypes_epochs 5 --instance_prototype random --num_instance_prototypes 500 --experiment_name baselinev2+ccd
# # rewrite_ccd_40dprompt
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --num_instance_prototypes 500 --experiment_name rewrite_ccd_prompt40
# # rewrite_ccd_10dprompt
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 10 --static_prompt --dynamic_prompt --vector_length 10 --freeze_prototypes_epochs 5 --instance_prototype random --num_instance_prototypes 500 --experiment_name rewrite_ccd_prompt10
# # rewrite_ccd_40dprompt_wodp
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --num_instance_prototypes 500 --experiment_name rewrite_ccd_prompt40_wodp
# # rewrite_ccd_40dprompt_wosp
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --num_instance_prototypes 500 --experiment_name rewrite_ccd_prompt40_wosp
# # rewrite_ccd_prompt40_conpro500
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --experiment_name rewrite_ccd_prompt40_conpro500
# # full_coma
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --experiment_name full_coma

# # full_coma_wosp
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --experiment_name full_coma_wosp
# # full_coma_wodp
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --experiment_name full_coma_wodp

# # full_coma_wogia
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --lambda_gia 0 --experiment_name full_coma_wogia
# # full_coma_wotca
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --lambda_tca 0 --experiment_name full_coma_wotca
# # full_coma_woipa
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --lambda_ipa 0 --experiment_name full_coma_woipa
# # full_coma_wocpa
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --lambda_cpa 0 --experiment_name full_coma_wocpa
# # full_coma_woorth
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --experiment_name full_coma_woorth

# # full_coma_prompt10
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 10 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --experiment_name full_coma_prompt10
# # full_coma_prompt20
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 20 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --experiment_name full_coma_prompt20
# # full_coma_prompt30
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 30 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --experiment_name full_coma_prompt30
# # full_coma_prompt40
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --experiment_name full_coma_prompt40
# # full_coma_prompt50
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 50 --static_prompt --dynamic_prompt --vector_length 40 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 500 --prototype_orth --experiment_name full_coma_prompt50


# # full_coma_conpro100
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 30 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 100 --prototype_orth --experiment_name full_coma_conpro100
# # full_coma_conpro300
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 30 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 300 --prototype_orth --experiment_name full_coma_conpro300
# # full_coma_conpro750
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 30 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 750 --prototype_orth --experiment_name full_coma_conpro750
# # full_coma_conpro1000
# CUDA_VISIBLE_DEVICES=0,1 python ./conmap/models/conmap/conmap_pretrain.py --run_id "${RUN_ID}" --gpus 2 --seed 42 --batch_size 72 --num_workers 8 --mixed_precision bf16 --rewrite --concept_decompose --max_concepts 40 --static_prompt --dynamic_prompt --vector_length 30 --freeze_prototypes_epochs 5 --instance_prototype random --concept_prototype random --num_instance_prototypes 500 --num_concept_prototypes 1000 --prototype_orth --experiment_name full_coma_conpro1000