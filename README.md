# Fine-Tuning DeepSeek-R1 on Medical Chain-of-Thought Dataset

> **Learning Project** — Built to explore LLM fine-tuning techniques using free cloud compute, with a focus on medical reasoning and Chain-of-Thought (CoT) prompting.

---

## Overview

This project fine-tunes **DeepSeek-R1-Distill-Llama-8B**, a reasoning-focused large language model, on a medical Chain-of-Thought dataset. The goal is to produce a model that doesn't just answer medical questions — it *thinks through them step-by-step*, mimicking the diagnostic reasoning process of a medical expert.

The entire training pipeline runs on **Google Colab's free-tier Tesla T4 GPU**, made possible through aggressive memory optimization via the Unsloth library and 4-bit quantization.

---

## Motivation

Medical question answering is a high-stakes domain where reasoning quality matters as much as the final answer. Standard LLMs often produce fluent but poorly reasoned responses. This project explores whether fine-tuning on structured Chain-of-Thought data — where the model explicitly lays out its reasoning inside `<think>...</think>` tags before giving a final answer — leads to more reliable, interpretable outputs.

This was done purely for **learning purposes**: to understand the end-to-end workflow of fine-tuning a modern LLM, including data preprocessing, LoRA adapter setup, training monitoring, and inference comparison.

---

## Model

| Property | Value |
|---|---|
| Base Model | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` |
| Architecture | Llama-based, 8B parameters |
| Quantization | 4-bit (via bitsandbytes) |
| Max Sequence Length | 2048 tokens |
| Fine-Tuning Method | LoRA (Low-Rank Adaptation) |

---

## Dataset

**[FreedomIntelligence/medical-o1-reasoning-SFT](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT)**

- Language: English
- Split used: `train[:500]` (first 500 examples)
- Each example contains:
  - `Question` — a clinical medical question
  - `Complex_CoT` — a detailed, step-by-step chain of thought reasoning
  - `Response` — the final concise answer

---

## Key Libraries & Tools

| Library | Purpose |
|---|---|
| **[Unsloth](https://github.com/unslothai/unsloth)** | 2x faster fine-tuning with optimized CUDA kernels; reduces VRAM usage significantly |
| **Transformers** (HuggingFace) | Model loading, tokenization, and inference |
| **TRL** (`SFTTrainer`) | Supervised Fine-Tuning trainer with built-in dataset handling |
| **PEFT / LoRA** | Parameter-efficient fine-tuning — only trains a small adapter instead of all 8B weights |
| **bitsandbytes** | 4-bit quantization to load the model within T4 VRAM limits |
| **Datasets** (HuggingFace) | Loading and preprocessing the medical CoT dataset |
| **WandB** | Experiment tracking — logs training loss, steps, and metrics in real-time |
| **PyTorch** | Underlying deep learning framework |
| **Google Colab** | Free cloud GPU environment (Tesla T4, ~15 GB VRAM) |

---

## Compute Environment

- **Platform:** Google Colab (free tier)
- **GPU:** NVIDIA Tesla T4
- **VRAM:** ~14.7 GB
- **CUDA Version:** 12.4
- **PyTorch:** 2.6.0+cu124

The T4 GPU alone would not be sufficient to fine-tune an 8B model under normal circumstances. The combination of **4-bit quantization** + **Unsloth's optimized patching** + **LoRA** (which freezes base weights and only trains ~42M parameters out of 8B) makes it feasible on free-tier hardware.

---

## Architecture: Chain-of-Thought Prompting

The training prompt enforces a structured reasoning format:

```
### Instruction:
You are a medical expert with advanced knowledge in clinical reasoning, diagnostics, and treatment planning.
Please answer the following medical question.

### Question:
{question}

### Response:
<think>
{step-by-step chain of thought reasoning}
</think>
{final concise answer}
```

The `<think>` block forces the model to externalize its reasoning before committing to an answer — a technique inspired by OpenAI's o1 and DeepSeek-R1 reasoning models.

---

## LoRA Fine-Tuning Configuration

LoRA injects small trainable matrices into the model's attention and MLP layers, leaving the original weights frozen.

```python
r = 16                        # Rank of the LoRA matrices
lora_alpha = 16               # Scaling factor
lora_dropout = 0              # No dropout for stability
bias = "none"
use_gradient_checkpointing = "unsloth"   # Memory-efficient checkpointing

target_modules = [
    "q_proj", "k_proj", "v_proj", "o_proj",   # Attention layers
    "gate_proj", "up_proj", "down_proj"        # MLP layers
]
```

**Trainable parameters:** ~41.9 million out of 8 billion (< 0.5% of total weights)

---

## Training Configuration

```python
per_device_train_batch_size = 2
gradient_accumulation_steps = 4     # Effective batch size = 8
num_train_epochs = 1
max_steps = 60
warmup_steps = 5
learning_rate = 2e-4
optimizer = "adamw_8bit"            # 8-bit Adam for memory efficiency
lr_scheduler = "linear"
weight_decay = 0.01
fp16 / bf16 = auto-detected
output_dir = "outputs"
```

Training is intentionally short (60 steps) to demonstrate the pipeline without exhausting free-tier GPU quotas.

---

## Results: Before vs. After Fine-Tuning

### Test Question
> *A 61-year-old woman with a long history of involuntary urine loss during activities like coughing or sneezing but no leakage at night undergoes a gynecological exam and Q-tip test. What would cystometry most likely reveal about her residual volume and detrusor contractions?*

**Before fine-tuning:** The model gave a partially correct but confused answer — misinterpreting the Q-tip test as checking for urethral obstruction and incorrectly concluding that detrusor contractions were abnormal.

**After fine-tuning:** The model correctly identified stress urinary incontinence, explained that the Q-tip test assesses urethral hypermobility, and accurately concluded that cystometry would show **normal residual volume** and **no involuntary detrusor contractions** — which is the clinically correct answer.

This demonstrates that even a short fine-tuning run on structured CoT data meaningfully improves reasoning quality.

---

## Project Structure

```
FineTuningDeepseek/
└── deepseek_r1_medical_cot_finetuning.ipynb    # Main notebook — full pipeline from setup to inference
```

---

## How to Run

1. Open `deepseek_r1_medical_cot_finetuning.ipynb` in **Google Colab**
2. Set runtime to **GPU (T4)** — Runtime → Change runtime type → T4 GPU
3. Set up your API keys as Colab Secrets (never paste them directly into the notebook):
   - Click the **key icon** in the left sidebar in Colab
   - Add the following two secrets:

   | Secret Name | Where to get it |
   |---|---|
   | `HF_TOKEN` | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — create a token with **read** access |
   | `WANDB_API_TOKEN` | [wandb.ai/authorize](https://wandb.ai/authorize) — copy your API key |

   > The notebook reads these via `userdata.get('HF_TOKEN')` and `userdata.get('WANDB_API_TOKEN')` — your keys are never hardcoded or exposed in the code.

4. Run all cells sequentially

> **Note:** WandB tracking is optional. If you don't want to use it, you can skip the WandB setup cell — it won't affect training.

---

## Learning Outcomes

- End-to-end LLM fine-tuning workflow on consumer-grade GPU
- Understanding of LoRA / PEFT and why it's effective for adapter-based training
- Structured prompt engineering with Chain-of-Thought (`<think>` tags)
- Using Unsloth to overcome VRAM constraints on free-tier hardware
- Experiment tracking with WandB
- Before/after inference comparison to evaluate fine-tuning impact

---

## Disclaimer

This project is intended purely for **educational and research purposes**. The fine-tuned model is not validated for clinical use and should not be used for actual medical diagnosis or treatment decisions.
