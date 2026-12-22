import torch

from pathlib import Path
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from peft import PeftModel

MODEL_PATH = "models/qwen2.5-0.5b-instruct"

ADAPTER_PATH = "outputs/amrbit-lora_v2"

OUTPUT_PATH = Path("outputs/amrbit-ai-merged")

# 1. Load tokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

# 2. Load original model

print("Loading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float32, local_files_only=True
).to("cpu")

# 3. Load trained LoRA adapter

print("Loading LoRA adapter...")

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH, is_trainable=False)

model.eval()

# 4. Merge weights

print("Merging weights...")

merged_model = model.merge_and_unload(safe_merge=True)

# 5. Convert to FP16

merged_model = merged_model.to(dtype=torch.float16)

merged_model.config.use_cache = True

# 6. Save standalone model

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

merged_model.save_pretrained(OUTPUT_PATH, safe_serialization=True)

tokenizer.save_pretrained(OUTPUT_PATH)

# 7. Inspect exported model

print("\n--- MERGE COMPLETED ---")

print("Model Type:", type(merged_model).__name__)

print("Total Parameters:", sum(p.numel() for p in merged_model.parameters()))

print(
    "LoRA Parameters Remaining:",
    sum(p.numel() for name, p in merged_model.named_parameters() if "lora_" in name),
)

print("\nExported Files:")

for file in OUTPUT_PATH.iterdir():
    if file.is_file():
        size = file.stat().st_size / 1024**2

        print(f"{file.name}: {size:.2f} MiB")

print("\nModel Path:", OUTPUT_PATH)
