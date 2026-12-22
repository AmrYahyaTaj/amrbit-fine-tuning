import json
import time
import random
import argparse
import torch

from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

import bitsandbytes as bnb


# ==========================================
# 1. Training configuration
# ==========================================

MODEL_PATH = "models/qwen2.5-0.5b-instruct"

EPOCHS = 3
LEARNING_RATE = 0.0002
GRAD_ACCUMULATION = 4

random.seed(42)
torch.manual_seed(42)

parser = argparse.ArgumentParser()
parser.add_argument("--cpu", action="store_true")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

use_amp = device == "cuda"

if device != "cuda":
    raise RuntimeError("This QLoRA experiment requires CUDA.")


dtype = torch.float16 if use_amp else torch.float32

OUTPUT_DIR = Path("outputs/qlora_smoke" if args.smoke else "outputs/amrbit-qlora")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", device)
print("Precision:", dtype)


# ==========================================
# 2. Load training data
# ==========================================


def load_dataset(path):

    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


train_data = load_dataset("datasets_v2/tokenized/train.jsonl")

validation_data = load_dataset("datasets_v2/tokenized/validation.jsonl")

if not train_data or not validation_data:
    raise ValueError("Dataset is empty")

if args.smoke:
    train_data = train_data[:4]
    validation_data = validation_data[:2]
    EPOCHS = 1

print("Training Samples:", len(train_data))
print("Validation Samples:", len(validation_data))


# ==========================================
# 3. Load original model
# ==========================================

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

print("\nLoading base model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=quantization_config,
    dtype=torch.float16,
    device_map={"": 0},
    local_files_only=True,
    attn_implementation="eager",
)

model.config.use_cache = False

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)

model.config.use_cache = False


# ==========================================
# 4. Configure LoRA
# ==========================================

print("\n--- Quantization Inspection ---")

quantized_layers = 0

for name, module in model.named_modules():
    if isinstance(module, bnb.nn.Linear4bit):
        quantized_layers += 1

print("Loaded in 4-bit:", model.is_loaded_in_4bit)

print("Quantized Linear Layers:", quantized_layers)

print("Model Memory:", round(model.get_memory_footprint() / 1024**3, 3), "GiB")

if quantized_layers == 0:
    raise RuntimeError("No 4-bit layers detected")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    inference_mode=False,
)

model = get_peft_model(model, lora_config)

model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)

model.print_trainable_parameters()


# ==========================================
# 5. Optimizer
# ==========================================

trainable_parameters = [p for p in model.parameters() if p.requires_grad]

optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE)

scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=1024)


# ==========================================
# 6. Convert sample to tensors
# ==========================================


def make_batch(sample):

    return {
        key: torch.tensor([sample[key]], dtype=torch.long, device=device)
        for key in ["input_ids", "attention_mask", "labels"]
    }


# ==========================================
# 7. Validation
# ==========================================


def validate():

    model.eval()

    losses = []

    with torch.no_grad():
        for sample in validation_data:
            batch = make_batch(sample)

            with torch.autocast(
                device_type=device, dtype=torch.float16, enabled=use_amp
            ):
                outputs = model(**batch)

            losses.append(outputs.loss.item())

    return sum(losses) / len(losses)


# ==========================================
# 8. Actual training
# ==========================================

print("\nStarting LoRA training...")

start_time = time.perf_counter()

best_val_loss = float("inf")

history = []
global_step = 0

for epoch in range(EPOCHS):
    model.train()

    random.shuffle(train_data)

    epoch_loss = 0.0

    for offset in range(0, len(train_data), GRAD_ACCUMULATION):
        group = train_data[offset : offset + GRAD_ACCUMULATION]

        optimizer.zero_grad(set_to_none=True)

        group_loss = 0.0

        for sample in group:
            batch = make_batch(sample)

            # Forward pass
            with torch.autocast(
                device_type=device, dtype=torch.float16, enabled=use_amp
            ):
                outputs = model(**batch)

                loss = outputs.loss

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss")

            group_loss += loss.item()
            epoch_loss += loss.item()

            # Backpropagation
            scaler.scale(loss / len(group)).backward()

            del outputs, loss, batch

        # Gradient clipping
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)

        # Update LoRA weights
        previous_scale = scaler.get_scale()

        scaler.step(optimizer)
        scaler.update()

        global_step += 1

        updated = scaler.get_scale() >= previous_scale

        print(
            f"Epoch: {epoch + 1}/{EPOCHS} | "
            f"Step: {global_step} | "
            f"Loss: {group_loss / len(group):.6f} | "
            f"Updated: {updated}"
        )

    average_loss = epoch_loss / len(train_data)

    validation_loss = validate()

    print("\n--- Epoch Summary ---")
    print("Epoch:", epoch + 1)
    print("Training Loss:", average_loss)
    print("Validation Loss:", validation_loss)

    history.append(
        {
            "epoch": epoch + 1,
            "train_loss": average_loss,
            "validation_loss": validation_loss,
        }
    )

    # Save the best adapter
    if validation_loss < best_val_loss:
        best_val_loss = validation_loss

        model.save_pretrained(OUTPUT_DIR, safe_serialization=True)

        tokenizer.save_pretrained(OUTPUT_DIR)

        print("Best adapter saved.")


# ==========================================
# 9. Verify trained weights
# ==========================================

max_lora_b = max(
    (
        p.detach().abs().max().item()
        for name, p in model.named_parameters()
        if "lora_B" in name
    ),
    default=0.0,
)

print("\nMax absolute LoRA B value:", max_lora_b)

if max_lora_b == 0:
    print("WARNING: No LoRA B update detected.")


# ==========================================
# 10. Save training results
# ==========================================

elapsed = time.perf_counter() - start_time

with open(OUTPUT_DIR / "training_log.json", "w", encoding="utf-8") as file:
    json.dump(history, file, indent=4)

print("\n--- Training Completed ---")
print("Optimizer Step Attempts:", global_step)
print("Best Validation Loss:", best_val_loss)
print("Training Time:", round(elapsed, 2), "seconds")

if device == "cuda":
    peak_memory = torch.cuda.max_memory_allocated() / 1024**3

    print("Peak Allocated VRAM:", round(peak_memory, 2), "GiB")

print("Adapter Path:", OUTPUT_DIR)
