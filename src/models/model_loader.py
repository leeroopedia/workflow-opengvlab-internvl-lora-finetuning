"""
Model loading utilities for InternVL.

Loads InternVLChatModel from a HuggingFace checkpoint and optionally
applies LoRA adapters and freeze configuration.
"""

import logging
from typing import Any, Dict, Optional, Tuple

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)


def _freeze_params(module: torch.nn.Module) -> None:
    """Freeze all parameters in a module."""
    for param in module.parameters():
        param.requires_grad = False


def load_internvl_model(
    model_name_or_path: str,
    torch_dtype: torch.dtype = torch.bfloat16,
    freeze_backbone: bool = True,
    freeze_llm: bool = True,
    freeze_mlp: bool = True,
    use_llm_lora: int = 0,
    use_backbone_lora: int = 0,
    use_flash_attention: bool = True,
) -> Tuple[Any, AutoTokenizer]:
    """Load an InternVL model and tokenizer, optionally applying LoRA.

    The loading sequence mirrors the upstream training script:
    1. Load the base model from checkpoint.
    2. Freeze requested components.
    3. Inject LoRA adapters if requested.

    Args:
        model_name_or_path: HuggingFace model ID or local path.
        torch_dtype: Weight precision (default: bfloat16).
        freeze_backbone: Freeze the vision backbone.
        freeze_llm: Freeze the language model (base weights).
        freeze_mlp: Freeze the MLP projector.
        use_llm_lora: LoRA rank for LLM. 0 = disabled.
        use_backbone_lora: LoRA rank for vision backbone. 0 = disabled.
        use_flash_attention: Enable Flash Attention 2.

    Returns:
        Tuple of (model, tokenizer).
    """
    from src.models.lora_wrapper import wrap_backbone_lora, wrap_llm_lora

    logger.info("Loading model from: %s", model_name_or_path)

    config = AutoConfig.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
    )

    if use_flash_attention and hasattr(config, "llm_config"):
        config.llm_config.attn_implementation = "flash_attention_2"

    model = AutoModel.from_pretrained(
        model_name_or_path,
        config=config,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        use_fast=False,
    )

    # --- Freeze configuration ---
    if freeze_backbone:
        logger.info("Freezing vision backbone")
        _freeze_params(model.vision_model)

    if freeze_llm:
        logger.info("Freezing LLM (base weights)")
        model.language_model = model.language_model.eval()
        _freeze_params(model.language_model)

    if freeze_mlp:
        logger.info("Freezing MLP projector")
        _freeze_params(model.mlp1)

    # --- LoRA injection ---
    if use_backbone_lora > 0:
        wrap_backbone_lora(
            model,
            r=use_backbone_lora,
            lora_alpha=2 * use_backbone_lora,
        )
        model.config.use_backbone_lora = use_backbone_lora

    if use_llm_lora > 0:
        wrap_llm_lora(
            model,
            r=use_llm_lora,
            lora_alpha=2 * use_llm_lora,
        )
        model.config.use_llm_lora = use_llm_lora

    # Log trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model loaded: total params=%s, trainable params=%s (%.2f%%)",
        f"{total_params:,}",
        f"{trainable_params:,}",
        100 * trainable_params / total_params if total_params > 0 else 0,
    )

    return model, tokenizer
