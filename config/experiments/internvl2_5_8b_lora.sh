#!/usr/bin/env bash
# ============================================================================
# InternVL2.5-8B LoRA Fine-tuning
#
# Trains LoRA adapters (rank 16) on the LLM component while freezing
# all base model parameters. Requires 2x 80GB GPUs (e.g. A100).
#
# Usage:
#   bash config/experiments/internvl2_5_8b_lora.sh
# ============================================================================

set -euo pipefail

# ---- Paths ----
MODEL_NAME="OpenGVLab/InternVL2_5-8B"
META_PATH="config/data/custom_dataset_example.json"
OUTPUT_DIR="output/internvl2_5_8b_lora"

# ---- Hardware ----
GPUS=${GPUS:-2}

# ---- Launch ----
deepspeed --num_gpus "$GPUS" scripts/train.py \
    --model_name_or_path "$MODEL_NAME" \
    --meta_path "$META_PATH" \
    --conv_style "internvl2_5" \
    --output_dir "$OUTPUT_DIR" \
    --overwrite_output_dir True \
    \
    --freeze_backbone True \
    --freeze_llm True \
    --freeze_mlp True \
    --use_llm_lora 16 \
    --drop_path_rate 0.0 \
    \
    --force_image_size 448 \
    --down_sample_ratio 0.5 \
    --dynamic_image_size True \
    --use_thumbnail True \
    --max_dynamic_patch 6 \
    --pad2square False \
    --max_seq_length 8192 \
    \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --num_train_epochs 1 \
    --learning_rate 4e-5 \
    --weight_decay 0.05 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --bf16 True \
    --tf32 True \
    --gradient_checkpointing True \
    --logging_steps 1 \
    --save_strategy "steps" \
    --save_steps 200 \
    --save_total_limit 3 \
    --dataloader_num_workers 4 \
    --group_by_length True \
    --report_to "none" \
    --deepspeed "config/deepspeed/zero_stage1.json"
