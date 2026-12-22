import json
import math
from pathlib import Path
from safetensors import safe_open

MODEL_PATH = Path("models/qwen2.5-0.5b-instruct")

# Read model configuration
with open(MODEL_PATH / "config.json", encoding="utf-8") as file:
    config = json.load(file)

print("\n--- Model Configuration ---")

for key in [
    "architectures",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
]:
    print(f"{key}: {config.get(key)}")


# Inspect model weights
print("\n--- Model Weights ---")

total_parameters = 0

with safe_open(MODEL_PATH / "model.safetensors", framework="pt", device="cpu") as file:
    keys = list(file.keys())

    print("Total Tensors:", len(keys))

    for name in keys:
        shape = file.get_slice(name).get_shape()

        total_parameters += math.prod(shape)

        print(f"{name} | Shape: {shape}")

    # Read actual weight values
    weight = file.get_tensor("model.layers.0.self_attn.q_proj.weight")

    print("\n--- Weight Sample ---")
    print(weight[:5, :5])

print("\nStored Parameters:", f"{total_parameters:,}")
