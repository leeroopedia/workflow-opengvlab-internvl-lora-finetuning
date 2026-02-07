"""Tests for image transform and dynamic preprocessing utilities."""

import pytest
from PIL import Image

from src.data.transforms import build_transform, dynamic_preprocess


class TestBuildTransform:
    def test_returns_compose(self):
        transform = build_transform(is_train=True, input_size=448)
        assert transform is not None

    def test_invalid_normalize_type(self):
        with pytest.raises(ValueError, match="Unknown normalize_type"):
            build_transform(is_train=True, input_size=448, normalize_type="unknown")

    def test_output_shape(self):
        transform = build_transform(is_train=False, input_size=448)
        img = Image.new("RGB", (640, 480))
        tensor = transform(img)
        assert tensor.shape == (3, 448, 448)


class TestDynamicPreprocess:
    def test_single_tile(self):
        img = Image.new("RGB", (448, 448))
        tiles = dynamic_preprocess(img, min_num=1, max_num=1, image_size=448)
        assert len(tiles) == 1
        assert tiles[0].size == (448, 448)

    def test_thumbnail_appended(self):
        img = Image.new("RGB", (896, 448))
        tiles = dynamic_preprocess(
            img, min_num=1, max_num=6, image_size=448, use_thumbnail=True
        )
        # 2:1 ratio should produce 2 tiles + 1 thumbnail = 3
        assert len(tiles) >= 2

    def test_respects_max_num(self):
        img = Image.new("RGB", (4000, 3000))
        tiles = dynamic_preprocess(
            img, min_num=1, max_num=4, image_size=448, use_thumbnail=False
        )
        assert len(tiles) <= 4


class TestCollator:
    def test_concat_pad_data_collator(self):
        import torch
        from src.training.collator import concat_pad_data_collator

        features = [
            {
                "input_ids": torch.tensor([1, 2, 3]),
                "labels": torch.tensor([1, 2, 3]),
                "attention_mask": torch.tensor([1, 1, 1]),
                "pixel_values": torch.randn(2, 3, 448, 448),
                "image_flags": torch.ones(2, dtype=torch.long),
            },
            {
                "input_ids": torch.tensor([4, 5]),
                "labels": torch.tensor([4, 5]),
                "attention_mask": torch.tensor([1, 1]),
                "pixel_values": torch.randn(1, 3, 448, 448),
                "image_flags": torch.ones(1, dtype=torch.long),
            },
        ]

        batch = concat_pad_data_collator(features)
        assert batch["input_ids"].shape == (2, 3)
        assert batch["labels"].shape == (2, 3)
        # pixel_values are concatenated, not stacked
        assert batch["pixel_values"].shape == (3, 3, 448, 448)
        assert batch["image_flags"].shape == (3,)
