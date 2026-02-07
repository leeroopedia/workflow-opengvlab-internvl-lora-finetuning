#!/usr/bin/env python3
"""
Train InternVL with LoRA adapters.

This is the main entry point for LoRA fine-tuning. It loads a pretrained
InternVL model, injects LoRA adapters, and trains on a custom multimodal
dataset using the HuggingFace Trainer.

Usage:
    # Single-node, multi-GPU with DeepSpeed
    deepspeed --num_gpus 2 scripts/train.py \\
        --model_name_or_path OpenGVLab/InternVL2_5-8B \\
        --meta_path config/data/custom_dataset.json \\
        --use_llm_lora 16 \\
        --output_dir output/lora_finetune \\
        --deepspeed config/deepspeed/zero_stage1.json

    # Minimal example
    python scripts/train.py \\
        --model_name_or_path OpenGVLab/InternVL2_5-8B \\
        --meta_path config/data/custom_dataset.json \\
        --use_llm_lora 16 \\
        --output_dir output/lora_finetune
"""

import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from transformers import (
    HfArgumentParser,
    TrainingArguments,
    set_seed,
)

from src.data.dataset import build_datasets
from src.models.model_loader import load_internvl_model
from src.training.arguments import DataTrainingArguments, ModelArguments
from src.training.trainer import create_trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Set seed for reproducibility
    set_seed(training_args.seed)

    logger.info("=" * 60)
    logger.info("InternVL LoRA Fine-tuning")
    logger.info("=" * 60)
    logger.info("Model: %s", model_args.model_name_or_path)
    logger.info("LLM LoRA rank: %d", model_args.use_llm_lora)
    logger.info("Backbone LoRA rank: %d", model_args.use_backbone_lora)
    logger.info("Freeze LLM: %s", model_args.freeze_llm)
    logger.info("Freeze backbone: %s", model_args.freeze_backbone)
    logger.info("Freeze MLP: %s", model_args.freeze_mlp)
    logger.info("Dataset meta: %s", data_args.meta_path)
    logger.info("Output dir: %s", training_args.output_dir)
    logger.info("=" * 60)

    # Step 1: Load model with LoRA adapters
    logger.info("Step 1/3: Loading model and injecting LoRA adapters...")
    model, tokenizer = load_internvl_model(
        model_name_or_path=model_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        freeze_backbone=model_args.freeze_backbone,
        freeze_llm=model_args.freeze_llm,
        freeze_mlp=model_args.freeze_mlp,
        use_llm_lora=model_args.use_llm_lora,
        use_backbone_lora=model_args.use_backbone_lora,
    )

    # Calculate num_image_token from model config
    num_image_token = int(
        (data_args.force_image_size / 14) ** 2
        * (data_args.down_sample_ratio ** 2)
    )
    logger.info("Image tokens per tile: %d", num_image_token)

    # Step 2: Build datasets
    logger.info("Step 2/3: Building training dataset...")
    train_dataset = build_datasets(
        meta_path=data_args.meta_path,
        tokenizer=tokenizer,
        template_name=data_args.conv_style,
        num_image_token=num_image_token,
        image_size=data_args.force_image_size,
        dynamic_image_size=data_args.dynamic_image_size,
        use_thumbnail=data_args.use_thumbnail,
        min_dynamic_patch=data_args.min_dynamic_patch,
        max_dynamic_patch=data_args.max_dynamic_patch,
        normalize_type=data_args.normalize_type,
        max_seq_length=data_args.max_seq_length,
    )

    # Enable gradient checkpointing if requested
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Step 3: Train
    logger.info("Step 3/3: Starting training...")
    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        training_args=training_args,
    )

    # Resume from checkpoint if available
    checkpoint = None
    if training_args.resume_from_checkpoint:
        checkpoint = training_args.resume_from_checkpoint
        logger.info("Resuming from checkpoint: %s", checkpoint)

    trainer.train(resume_from_checkpoint=checkpoint)

    # Save the final model
    trainer.save_model()
    logger.info("Training complete. Model saved to: %s", training_args.output_dir)


if __name__ == "__main__":
    main()
