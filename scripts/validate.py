#!/usr/bin/env python3
"""
Validate a merged InternVL model by loading it and running a test inference.

Use this script after merging LoRA adapters to verify the resulting model
loads correctly and produces sensible outputs.

Usage:
    python scripts/validate.py \\
        --model_path output/merged_model \\
        --image_path /path/to/test_image.jpg \\
        --prompt "Describe this image."
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from PIL import Image
from transformers import AutoConfig, AutoModel, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a merged InternVL model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the merged model directory.",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        default=None,
        help="Optional path to a test image.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Describe this image in detail.",
        help="Text prompt for inference.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate.",
    )
    args = parser.parse_args()

    logger.info("Loading model from: %s", args.model_path)

    config = AutoConfig.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )

    # Verify no LoRA adapters are present in the merged model
    backbone_lora = getattr(config, "use_backbone_lora", 0)
    llm_lora = getattr(config, "use_llm_lora", 0)
    if backbone_lora > 0 or llm_lora > 0:
        logger.warning(
            "Config still has LoRA flags set (backbone=%d, llm=%d). "
            "This may not be a properly merged model.",
            backbone_lora, llm_lora,
        )

    model = AutoModel.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        config=config,
        trust_remote_code=True,
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        use_fast=False,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    logger.info("Model loaded successfully on %s", device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Total parameters: %s", f"{total_params:,}")

    # Run inference if model has chat method
    if hasattr(model, "chat") and args.image_path:
        logger.info("Running test inference...")

        from src.data.transforms import build_transform, dynamic_preprocess

        image = Image.open(args.image_path).convert("RGB")
        transform = build_transform(is_train=False, input_size=448)

        tiles = dynamic_preprocess(
            image, min_num=1, max_num=6, image_size=448, use_thumbnail=True
        )
        pixel_values = torch.stack([transform(t) for t in tiles]).to(
            device=device, dtype=torch.bfloat16
        )

        generation_config = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
        }

        response = model.chat(
            tokenizer=tokenizer,
            pixel_values=pixel_values,
            question=args.prompt,
            generation_config=generation_config,
        )
        logger.info("Prompt: %s", args.prompt)
        logger.info("Response: %s", response)

    elif not args.image_path:
        logger.info(
            "No image provided. Model loaded successfully — "
            "pass --image_path to run a test inference."
        )

    logger.info("Validation complete.")


if __name__ == "__main__":
    main()
