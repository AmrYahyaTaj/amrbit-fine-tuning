import json
import time
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "models/qwen2.5-0.5b-instruct"

# Select hardware
device = "cuda" if torch.cuda.is_available() else "cpu"

dtype = torch.float16 if device == "cuda" else torch.float32

print("Device:", device)
print("Precision:", dtype)

# Load tokenizer
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

# Load model
print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=dtype, local_files_only=True, attn_implementation="eager"
)

model = model.to(device)
model.eval()

# Count parameters
parameters = sum(p.numel() for p in model.parameters())

print("Parameters:", f"{parameters:,}")


# Generate an answer
def generate_answer(question):

    messages = [{"role": "user", "content": question}]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    new_tokens = output[0, inputs["input_ids"].shape[1] :]

    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return {
        "question": question,
        "answer": answer,
        "input_tokens": inputs["input_ids"].shape[1],
        "output_tokens": len(new_tokens),
        "time_seconds": round(elapsed, 3),
    }


# Test questions before training
with open("datasets/test.jsonl", encoding="utf-8") as file:
    test_samples = [json.loads(line) for line in file if line.strip()]

questions = [sample["messages"][0]["content"] for sample in test_samples]

results = []

for question in questions:
    result = generate_answer(question)

    results.append(result)

    print("\nQuestion:", question)
    print("Answer:", result["answer"])
    print("Input Tokens:", result["input_tokens"])
    print("Output Tokens:", result["output_tokens"])
    print("Time:", result["time_seconds"], "seconds")

# Save baseline results
Path("outputs").mkdir(exist_ok=True)

with open("outputs/baseline.json", "w", encoding="utf-8") as file:
    json.dump(results, file, ensure_ascii=False, indent=4)

print("\nBaseline saved successfully.")

# Interactive chat
while True:
    try:
        question = input("\nYou: ")

    except KeyboardInterrupt:
        break

    if question.lower().strip() == "exit":
        break

    if not question.strip():
        continue

    result = generate_answer(question)

    print("AI:", result["answer"])
    print("Tokens:", result["output_tokens"])
    print("Time:", result["time_seconds"], "seconds")
