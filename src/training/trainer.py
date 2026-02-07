"""
Training orchestration for InternVL LoRA fine-tuning.

Wraps HuggingFace Trainer setup with InternVL-specific configuration
(data collation, gradient checkpointing, etc.).
"""

import logging
from typing import Any, Optional

from transformers import Trainer, TrainingArguments

from src.training.collator import concat_pad_data_collator

logger = logging.getLogger(__name__)


def create_trainer(
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    training_args: TrainingArguments,
    max_item_length: Optional[int] = None,
) -> Trainer:
    """Create a HuggingFace Trainer for InternVL LoRA fine-tuning.

    Args:
        model: The InternVL model (with LoRA adapters injected).
        tokenizer: HuggingFace tokenizer.
        train_dataset: Training dataset (typically a ``ConcatDataset``).
        training_args: HuggingFace ``TrainingArguments``.
        max_item_length: Optional max sequence length for the collator.

    Returns:
        Configured ``Trainer`` instance.
    """
    def collator_fn(features):
        return concat_pad_data_collator(
            features,
            pad_id=tokenizer.pad_token_id or 0,
            max_item_length=max_item_length,
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=collator_fn,
    )

    logger.info("Trainer created with %d training samples", len(train_dataset))
    return trainer
