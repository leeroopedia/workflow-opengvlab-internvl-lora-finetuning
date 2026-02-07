"""
Data collators for batching multimodal training samples.

The ``concat_pad_data_collator`` pads sequences to uniform length and
concatenates pixel values across the batch (rather than stacking), which
is required by InternVL's variable-tile image pipeline.
"""

from typing import Any, Dict, List, Optional

import torch

from src.utils.constants import IGNORE_INDEX


def concat_pad_data_collator(
    features: List[Dict[str, Any]],
    pad_id: int = 0,
    max_item_length: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Collate a batch of multimodal training samples.

    Pads ``input_ids``, ``labels``, and ``attention_mask`` to the longest
    sequence in the batch (or *max_item_length*). Concatenates
    ``pixel_values`` and ``image_flags`` along the batch dimension.

    Args:
        features: List of sample dicts from the dataset.
        pad_id: Token ID used for padding ``input_ids``.
        max_item_length: Optional maximum sequence length to enforce.

    Returns:
        Batch dict ready for the model forward pass.
    """
    first = features[0]
    batch: Dict[str, Any] = {}

    # Determine padding length
    if "input_ids" in first:
        lengths = [f["input_ids"].size(0) for f in features]
        max_len = max(lengths)
        if max_item_length is not None:
            max_len = min(max_len, max_item_length)

        # Pad input_ids, labels, attention_mask
        padded_input_ids = []
        padded_labels = []
        padded_attention_mask = []

        for f in features:
            seq_len = f["input_ids"].size(0)
            if seq_len < max_len:
                pad_len = max_len - seq_len
                padded_input_ids.append(
                    torch.cat([f["input_ids"], torch.full((pad_len,), pad_id, dtype=f["input_ids"].dtype)])
                )
                padded_labels.append(
                    torch.cat([f["labels"], torch.full((pad_len,), IGNORE_INDEX, dtype=f["labels"].dtype)])
                )
                padded_attention_mask.append(
                    torch.cat([f["attention_mask"], torch.zeros(pad_len, dtype=f["attention_mask"].dtype)])
                )
            elif seq_len > max_len:
                padded_input_ids.append(f["input_ids"][:max_len])
                padded_labels.append(f["labels"][:max_len])
                padded_attention_mask.append(f["attention_mask"][:max_len])
            else:
                padded_input_ids.append(f["input_ids"])
                padded_labels.append(f["labels"])
                padded_attention_mask.append(f["attention_mask"])

        batch["input_ids"] = torch.stack(padded_input_ids)
        batch["labels"] = torch.stack(padded_labels)
        batch["attention_mask"] = torch.stack(padded_attention_mask)

    # Concatenate pixel_values and image_flags (not stack)
    if "pixel_values" in first:
        batch["pixel_values"] = torch.cat(
            [f["pixel_values"] for f in features], dim=0
        )

    if "image_flags" in first:
        batch["image_flags"] = torch.cat(
            [f["image_flags"] for f in features], dim=0
        )

    return batch
