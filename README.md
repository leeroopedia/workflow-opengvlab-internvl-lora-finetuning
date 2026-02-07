# InternVL LoRA Fine-tuning

> Parameter-efficient fine-tuning of InternVL vision-language models using Low-Rank Adaptation (LoRA) on custom multimodal datasets.

## Overview

### What is this?

This workflow adapts a pre-trained InternVL vision-language model to your custom domain by training small adapter matrices (LoRA) instead of updating all model weights. The result is a model that understands your specific images and tasks while requiring a fraction of the GPU resources needed for full fine-tuning.

### Why use this?

Full fine-tuning of large vision-language models demands 8+ high-end GPUs and produces multi-gigabyte checkpoints. LoRA fine-tuning achieves comparable quality while training less than 1% of the parameters, using as few as 2 GPUs with 80 GB VRAM each. After training, the adapters are merged back into the base model so there is zero overhead at inference time.

### When to use this?

Use this workflow when you want to adapt an InternVL model to a specific domain (medical imaging, document understanding, satellite imagery, etc.) but have limited compute. Start here — switch to full fine-tuning only if LoRA quality is insufficient.

**Example use cases:**
- Train the model to read and answer questions about domain-specific charts or diagrams
- Adapt visual question answering to a specialized vocabulary (e.g. radiology reports)
- Improve performance on a custom image captioning task

---

## Quick Start

### Prerequisites

- Python 3.10+
- 2x GPUs with 80 GB VRAM (e.g. A100-80GB) for 8B models
- CUDA 12.1+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-opengvlab-internvl-lora-finetuning.git
cd workflow-opengvlab-internvl-lora-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# 1. Prepare your data (JSONL format — see Data Preparation below)
# 2. Run LoRA training
deepspeed --num_gpus 2 scripts/train.py \
    --model_name_or_path OpenGVLab/InternVL2_5-8B \
    --meta_path config/data/custom_dataset_example.json \
    --use_llm_lora 16 \
    --output_dir output/lora_finetune \
    --deepspeed config/deepspeed/zero_stage1.json

# 3. Merge LoRA adapters into the base model
python scripts/merge_lora.py \
    --input_path output/lora_finetune \
    --output_path output/merged_model

# 4. Validate the merged model
python scripts/validate.py \
    --model_path output/merged_model \
    --image_path /path/to/test_image.jpg
```

---

## Project Structure

```
workflow-opengvlab-internvl-lora-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── deepspeed/
│   │   └── zero_stage1.json           # DeepSpeed ZeRO Stage 1 config
│   ├── data/
│   │   └── custom_dataset_example.json # Example dataset meta-file
│   └── experiments/
│       └── internvl2_5_8b_lora.sh     # Ready-to-run experiment script
├── src/
│   ├── data/
│   │   ├── dataset.py                 # LazySupervisedDataset and build_datasets
│   │   └── transforms.py             # Image transforms and dynamic tiling
│   ├── models/
│   │   ├── lora_wrapper.py            # LoRA adapter injection
│   │   └── model_loader.py           # Model loading with freeze + LoRA
│   ├── training/
│   │   ├── arguments.py               # ModelArguments, DataTrainingArguments
│   │   ├── collator.py               # Multimodal batch collation
│   │   └── trainer.py                # HuggingFace Trainer setup
│   └── utils/
│       └── constants.py               # Tokens and normalization constants
├── scripts/
│   ├── train.py                       # Main training entry point
│   ├── merge_lora.py                  # Merge LoRA adapters into base model
│   └── validate.py                    # Validate merged model
└── tests/
    └── test_transforms.py             # Unit tests
```

**Why this structure?** This follows standard ML project conventions: `src/` separates concerns into data, models, training, and utilities; `scripts/` provides clear entry points; `config/` externalizes hyperparameters and infrastructure settings. Each directory maps to a workflow stage so new contributors can navigate by concept.

---

## Configuration

### LoRA Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--use_llm_lora` | LoRA rank for the LLM. 0 = disabled. | `16` |
| `--use_backbone_lora` | LoRA rank for the vision backbone. 0 = disabled. | `0` |
| `--freeze_llm` | Freeze LLM base weights (LoRA adapters still trainable). | `True` |
| `--freeze_backbone` | Freeze the vision encoder. | `True` |
| `--freeze_mlp` | Freeze the MLP projector between vision and language. | `True` |

The LoRA scaling factor (`lora_alpha`) is automatically set to `2 * rank`. Target modules are selected based on the LLM architecture (InternLM2, Qwen2, LLaMA, Phi-3).

### Training Hyperparameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--learning_rate` | Peak learning rate. | `4e-5` |
| `--per_device_train_batch_size` | Batch size per GPU. | `4` |
| `--gradient_accumulation_steps` | Gradient accumulation steps. | `2` |
| `--num_train_epochs` | Number of training epochs. | `1` |
| `--warmup_ratio` | Warmup proportion of total steps. | `0.03` |
| `--lr_scheduler_type` | Learning rate schedule. | `cosine` |
| `--weight_decay` | Weight decay coefficient. | `0.05` |

### Data Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--meta_path` | Path to dataset meta JSON file. | *(required)* |
| `--conv_style` | Conversation template. | `internvl2_5` |
| `--force_image_size` | Image tile resolution. | `448` |
| `--dynamic_image_size` | Enable dynamic high-resolution tiling. | `True` |
| `--max_dynamic_patch` | Maximum tiles per image. | `6` |
| `--use_thumbnail` | Append a global thumbnail tile. | `True` |
| `--max_seq_length` | Maximum token sequence length. | `8192` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Training Data

Create JSONL annotation files where each line is a JSON object:

```json
{"image": "path/to/image.jpg", "conversations": [{"from": "human", "value": "<image>\nWhat is shown in this image?"}, {"from": "gpt", "value": "The image shows..."}]}
```

Then create a meta-file (JSON) referencing your JSONL files:

```json
{
    "my_dataset": {
        "root": "/path/to/images/",
        "annotation": "/path/to/train.jsonl",
        "repeat_time": 1,
        "length": 10000
    }
}
```

Multi-image and video inputs are supported. See `config/data/custom_dataset_example.json` for the format.

#### 2. Configure LoRA and Launch Training

For a quick start, use the provided experiment script:

```bash
bash config/experiments/internvl2_5_8b_lora.sh
```

Or customize via command-line arguments (see Configuration above).

#### 3. Merge LoRA Adapters

```bash
python scripts/merge_lora.py \
    --input_path output/lora_finetune \
    --output_path output/merged_model
```

This folds the LoRA adapter weights into the base model. The resulting checkpoint has no adapter overhead and works with all standard InternVL inference tools.

#### 4. Validate the Merged Model

```bash
python scripts/validate.py \
    --model_path output/merged_model \
    --image_path test_image.jpg \
    --prompt "Describe this image."
```

### Advanced Options

- **Backbone LoRA**: Add `--use_backbone_lora 16` to also adapt the vision encoder.
- **Resume training**: Pass `--resume_from_checkpoint output/lora_finetune/checkpoint-200`.
- **Single GPU**: Remove the `deepspeed` launcher and `--deepspeed` flag.
- **Custom LLM targets**: Modify `src/models/lora_wrapper.py` to add target modules for other architectures.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project uses standard Python conventions with type hints on all public function signatures.

---

## References

- [InternVL Repository](https://github.com/OpenGVLab/InternVL) — source implementation
- [InternVL2.5 Technical Report](https://arxiv.org/abs/2412.05271)
- [PEFT / LoRA Documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora)
- [DeepSpeed Documentation](https://www.deepspeed.ai/)

---

## License

This project follows the licensing terms of the [InternVL repository](https://github.com/OpenGVLab/InternVL). Please refer to the original repository for license details.
