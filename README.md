# AMRBIT Arabic LLM Fine-Tuning

A practical machine learning project focused on
fine-tuning a small language model for Arabic
enterprise tool classification using LoRA and QLoRA.

## Project Objectives

- Fine-tune a pretrained language model locally.
- Improve Arabic intent classification.
- Generate structured JSON tool calls.
- Compare LoRA and QLoRA performance.
- Evaluate accuracy and inference latency.
- Export and deploy the trained model using Ollama.

## Base Model

Qwen2.5-0.5B-Instruct

https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

## Training Hardware

| Component | Specification |
|---|---|
| GPU | NVIDIA Quadro P1000 |
| VRAM | 4 GB |
| RAM | 32 GB |
| CPU | Intel Core i7, 9th Generation |
| OS | Windows |
| CUDA | 12.6 PyTorch build |

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 3 |
| LoRA Rank | 8 |
| LoRA Alpha | 16 |
| LoRA Dropout | 0.05 |
| Learning Rate | 0.0002 |
| Gradient Accumulation | 4 |
| Optimizer | AdamW |
| Target Modules | q_proj, v_proj |
| QLoRA Quantization | 4-bit NF4 |
| Double Quantization | Enabled |
| QLoRA Compute Dtype | FP16 |

## Dataset

Two versions of the Arabic training dataset were
created to compare the effects of dataset development.

| Split | V1 | V2 |
|---|---:|---:|
| Training | 64 | 256 |
| Validation | 12 | 64 |
| Testing | 12 | 64 |
| Total | 88 | 384 |

Example:

Input:

كم مخزون عبوات 16 لتر؟

Expected output:

```json
{
    "tool": "get_stock",
    "arguments": {
        "product": "16L"
    }
}
```

## Evaluation Results

The following results compare the base model,
LoRA V2, and QLoRA using the same 64 test questions.

| Metric | Base Model | LoRA V2 | QLoRA |
|---|---:|---:|---:|
| Valid JSON | 0% | 100% | 100% |
| Correct Tool | 0% | 85.94% | 76.56% |
| Correct Arguments | 0% | 93.75% | 92.19% |
| Exact Match | 0% | 85.94% | 76.56% |

## Training Loss

| Epoch | LoRA V1 | LoRA V2 | QLoRA |
|---|---:|---:|---:|
| 1 | 2.426792 | 0.857463 | 0.907623 |
| 2 | 0.406636 | 0.024639 | 0.023522 |
| 3 | 0.072133 | 0.006408 | 0.005800 |

## Validation Loss

| Epoch | LoRA V1 | LoRA V2 | QLoRA |
|---|---:|---:|---:|
| 1 | 0.990878 | 0.055435 | 0.039773 |
| 2 | 0.078049 | 0.022360 | 0.004017 |
| 3 | 0.022496 | 0.017871 | 0.010106 |

LoRA V2 achieved the best exact-match performance
in this experiment, despite QLoRA achieving a lower
validation loss.

These results do not establish that LoRA is universally
better than QLoRA.

## Installation

Create a Python environment:

```powershell
py -3.12 -m venv .venv
```

Install PyTorch with CUDA 12.6 support:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
```

Install the remaining dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check GPU availability:

```powershell
.\.venv\Scripts\python.exe check_gpu.py
```

## Download the Base Model

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/qwen2.5-0.5b-instruct')"
```

## Dataset Tokenization

Use the provided V2 dataset:

```powershell
.\.venv\Scripts\python.exe tokenize_dataset_v2.py
```

## LoRA Training

```powershell
.\.venv\Scripts\python.exe train_lora_v2.py
```

## QLoRA Training

```powershell
.\.venv\Scripts\python.exe train_qlora.py
```

## Model Evaluation

```powershell
.\.venv\Scripts\python.exe evaluate_model_v2.py
.\.venv\Scripts\python.exe evaluate_qlora.py
```

## Merge the Best Adapter

Merge LoRA V2 with the original pretrained model:

```powershell
.\.venv\Scripts\python.exe merge_model.py
```

The merged model is saved in:

`outputs/amrbit-ai-merged/`

## GGUF Export

Create a separate environment:

```powershell
py -3.12 -m venv .venv-gguf

.\.venv-gguf\Scripts\python.exe -m pip install -r requirements-gguf.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Download llama.cpp:

```powershell
git clone https://github.com/ggml-org/llama.cpp.git
```

Use a converter revision compatible with the
installed GGUF dependencies.

```powershell
New-Item -ItemType Directory -Force outputs/gguf

.\.venv-gguf\Scripts\python.exe .\llama.cpp\convert_hf_to_gguf.py .\outputs\amrbit-ai-merged --outfile .\outputs\gguf\amrbit-ai-F16.gguf --outtype f16
```

## Deploy with Ollama

```powershell
ollama create amrbit-ai:f16 -f Modelfile
ollama run amrbit-ai:f16
```

## Reproducibility and Limitations

- Training scripts and datasets are included.
- Historical evaluation reports are included in `reports/`.
- Model weights and generated checkpoints are not included.
- Hardware and software versions may affect training results.
- The original model and converter revisions are not pinned.
- The test dataset is small and task-specific.
- The model is specialized for tool classification,
  not general-purpose conversation.

## Author

Amr Yahya — AMRBIT

AI Engineering | LLM Fine-Tuning | Model Evaluation