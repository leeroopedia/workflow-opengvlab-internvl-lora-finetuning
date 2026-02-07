#!/usr/bin/env python3
"""
Merge LoRA adapters into the base model weights.

After training, LoRA adapter weights exist as separate low-rank matrices.
This script folds them into the base model to produce a standalone checkpoint
with no inference overhead.

Usage:
    python scripts/merge_lora.py \\
        --input_path output/lora_finetune \\
        --output_path output/merged_model
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapters into the InternVL base model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to the LoRA-finetuned checkpoint directory.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path where the merged model will be saved.",
    )
    args = parser.parse_args()

    logger.info("Loading LoRA checkpoint from: %s", args.input_path)

    config = AutoConfig.from_pretrained(
        args.input_path,
        trust_remote_code=True,
    )
    model = AutoModel.from_pretrained(
        args.input_path,
        torch_dtype=torch.bfloat16,
        config=config,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.input_path,
        trust_remote_code=True,
        use_fast=False,
    )

    # Merge backbone LoRA (if present)
    if getattr(config, "use_backbone_lora", 0) > 0:
        logger.info("Merging vision backbone LoRA adapters...")
        model.vision_model = model.vision_model.merge_and_unload()
        config.use_backbone_lora = 0

    # Merge LLM LoRA (if present)
    if getattr(config, "use_llm_lora", 0) > 0:
        logger.info("Merging LLM LoRA adapters...")
        model.language_model = model.language_model.merge_and_unload()
        config.use_llm_lora = 0

    # Update model config
    model.config.use_backbone_lora = 0
    model.config.use_llm_lora = 0

    # Save merged model
    os.makedirs(args.output_path, exist_ok=True)
    logger.info("Saving merged model to: %s", args.output_path)
    model.save_pretrained(args.output_path)
    tokenizer.save_pretrained(args.output_path)

    logger.info("Merge complete. Merged model saved to: %s", args.output_path)


if __name__ == "__main__":
    main()
