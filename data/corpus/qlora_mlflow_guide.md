# QLoRA Fine-Tuning & MLflow Experiment Tracking

## 4-Bit Quantized Adapter Configuration
QLoRA freezes base model weights in 4-bit NormalFloat (`nf4`) with double quantization (`bnb_4bit_use_double_quant=True`) and trains lightweight LoRA adapters in `bfloat16` or `float16`. Standard starter adapter hyperparameters for 7B-class models are rank `r = 16`, scaling `lora_alpha = 32`, dropout `0.05`, learning rate `2e-4` with cosine decay, and target modules `q_proj`, `k_proj`, `v_proj`, and `o_proj`.

## VRAM Budgets & Hardware Reality
Fine-tuning a 3B to 7B model with 4-bit QLoRA and gradient checkpointing fits within a 16 GB T4 GPU when batch size is 2 with 8 gradient accumulation steps (effective batch size 16) and sequence length 1024. Laptops with 4 GB VRAM GPUs and legacy CUDA 11.4 drivers cannot run modern `bitsandbytes` 4-bit kernels locally and should run training on free cloud T4 runtimes while keeping evaluation reproducible on local CPU.

## MLflow Artifact Governance
Every training run logs dataset SHA-256 hash, adapter hyperparameters, training/validation loss curves, and held-out JSON schema accuracy before and after fine-tuning to MLflow so regressions are caught before model promotion.
