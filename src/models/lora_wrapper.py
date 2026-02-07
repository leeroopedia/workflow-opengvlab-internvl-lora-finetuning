"""
LoRA adapter injection for InternVL model components.

Wraps the language model and/or vision backbone with PEFT LoRA adapters
using architecture-aware target module selection.
"""

import logging
from typing import List, Optional

from peft import LoraConfig, get_peft_model

logger = logging.getLogger(__name__)

# Target modules by LLM architecture
_LLM_TARGET_MODULES = {
    "InternLM2ForCausalLM": [
        "attention.wqkv",
        "attention.wo",
        "feed_forward.w1",
        "feed_forward.w2",
        "feed_forward.w3",
    ],
    "Phi3ForCausalLM": [
        "mlp.down_proj",
        "mlp.gate_up_proj",
        "self_attn.o_proj",
        "self_attn.qkv_proj",
    ],
    "Qwen2ForCausalLM": [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.down_proj",
        "mlp.up_proj",
    ],
    "LlamaForCausalLM": [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.down_proj",
        "mlp.up_proj",
    ],
}

# Target modules for InternViT vision backbone
_BACKBONE_TARGET_MODULES = [
    "attn.qkv",
    "attn.proj",
    "mlp.fc1",
    "mlp.fc2",
]


def wrap_llm_lora(
    model: "InternVLChatModel",
    r: int = 128,
    lora_alpha: int = 256,
    lora_dropout: float = 0.05,
) -> None:
    """Inject LoRA adapters into the language model component.

    The target modules are selected automatically based on the LLM
    architecture (InternLM2, Qwen2, LLaMA, Phi-3).

    Args:
        model: InternVLChatModel instance.
        r: LoRA rank.
        lora_alpha: LoRA scaling factor (convention: ``2 * r``).
        lora_dropout: Dropout probability for LoRA layers.
    """
    llm_arch = type(model.language_model).__name__
    target_modules = _LLM_TARGET_MODULES.get(llm_arch)

    if target_modules is None:
        raise ValueError(
            f"Unsupported LLM architecture '{llm_arch}'. "
            f"Supported: {list(_LLM_TARGET_MODULES)}"
        )

    lora_config = LoraConfig(
        r=r,
        target_modules=target_modules,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        task_type="CAUSAL_LM",
    )

    model.language_model = get_peft_model(model.language_model, lora_config)
    model.language_model.enable_input_require_grads()
    model.language_model.print_trainable_parameters()
    logger.info(
        "Wrapped LLM (%s) with LoRA: r=%d, alpha=%d, dropout=%.2f",
        llm_arch, r, lora_alpha, lora_dropout,
    )


def wrap_backbone_lora(
    model: "InternVLChatModel",
    r: int = 128,
    lora_alpha: int = 256,
    lora_dropout: float = 0.05,
) -> None:
    """Inject LoRA adapters into the vision backbone (InternViT).

    Args:
        model: InternVLChatModel instance.
        r: LoRA rank.
        lora_alpha: LoRA scaling factor (convention: ``2 * r``).
        lora_dropout: Dropout probability for LoRA layers.
    """
    lora_config = LoraConfig(
        r=r,
        target_modules=_BACKBONE_TARGET_MODULES,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )

    model.vision_model = get_peft_model(model.vision_model, lora_config)
    model.vision_model.print_trainable_parameters()
    logger.info(
        "Wrapped vision backbone with LoRA: r=%d, alpha=%d, dropout=%.2f",
        r, lora_alpha, lora_dropout,
    )
