"""
Dataclass argument definitions for InternVL LoRA fine-tuning.

These arguments are parsed by ``HfArgumentParser`` and control model loading,
data processing, and LoRA configuration.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelArguments:
    """Arguments related to model loading, freezing, and LoRA configuration."""

    model_name_or_path: str = field(
        metadata={"help": "HuggingFace model ID or local checkpoint path."},
    )
    freeze_backbone: bool = field(
        default=True,
        metadata={"help": "Freeze the vision backbone parameters."},
    )
    freeze_llm: bool = field(
        default=True,
        metadata={"help": "Freeze the LLM base parameters."},
    )
    freeze_mlp: bool = field(
        default=True,
        metadata={"help": "Freeze the MLP projector parameters."},
    )
    unfreeze_lm_head: bool = field(
        default=False,
        metadata={"help": "Unfreeze the LM head even if LLM is frozen."},
    )
    use_backbone_lora: int = field(
        default=0,
        metadata={"help": "LoRA rank for the vision backbone. 0 = disabled."},
    )
    use_llm_lora: int = field(
        default=0,
        metadata={"help": "LoRA rank for the LLM. 0 = disabled. Typical value: 16."},
    )
    drop_path_rate: float = field(
        default=0.0,
        metadata={"help": "Stochastic depth rate for the ViT. 0.0 for LoRA."},
    )
    vision_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to separate vision model (for from-scratch assembly)."},
    )
    llm_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to separate LLM (for from-scratch assembly)."},
    )


@dataclass
class DataTrainingArguments:
    """Arguments related to training data and preprocessing."""

    meta_path: str = field(
        metadata={"help": "Path to the dataset meta JSON file."},
    )
    conv_style: str = field(
        default="internvl2_5",
        metadata={"help": "Conversation template name."},
    )
    max_seq_length: int = field(
        default=8192,
        metadata={"help": "Maximum sequence length for tokenization."},
    )
    force_image_size: int = field(
        default=448,
        metadata={"help": "Image tile resolution."},
    )
    down_sample_ratio: float = field(
        default=0.5,
        metadata={"help": "Vision feature downsampling ratio."},
    )
    dynamic_image_size: bool = field(
        default=False,
        metadata={"help": "Enable dynamic high-resolution tiling."},
    )
    use_thumbnail: bool = field(
        default=False,
        metadata={"help": "Append a global thumbnail tile."},
    )
    min_dynamic_patch: int = field(
        default=1,
        metadata={"help": "Minimum tile count for dynamic preprocessing."},
    )
    max_dynamic_patch: int = field(
        default=12,
        metadata={"help": "Maximum tile count for dynamic preprocessing."},
    )
    normalize_type: str = field(
        default="imagenet",
        metadata={"help": "Image normalization type: imagenet, clip, siglip."},
    )
    pad2square: bool = field(
        default=False,
        metadata={"help": "Pad images to square before resizing."},
    )
