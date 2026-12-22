import json
import time
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training

MODEL_PATH = "models/qwen2.5-0.5b-instruct"
ADAPTER_PATH = "outputs/amrbit-qlora"
TEST_PATH = "datasets_v2/test.jsonl"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print("Device:", device)

# 1. Load tokenizer and base model

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=quantization_config,
    dtype=torch.float16,
    device_map={"": 0},
    local_files_only=True,
    attn_implementation="eager",
)

base_model = prepare_model_for_kbit_training(
    base_model, use_gradient_checkpointing=False
)

# 2. Load trained LoRA adapter

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH, is_trainable=False)

model.eval()

# 3. Load test dataset

with open(TEST_PATH, encoding="utf-8") as file:
    test_data = [json.loads(line) for line in file if line.strip()]

# 4. Generate answers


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

    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return {
        "answer": answer,
        "time": elapsed,
        "tokens": len(new_tokens),
        "tokens_per_second": len(new_tokens) / elapsed,
    }


# 5. Evaluate a single answer


def evaluate_answer(answer, expected):

    scores = {
        "valid_json": False,
        "correct_tool": False,
        "correct_arguments": False,
        "exact_match": False,
    }

    try:
        parsed = json.loads(answer)

    except json.JSONDecodeError:
        return scores

    scores["valid_json"] = True

    if not isinstance(parsed, dict):
        return scores

    scores["correct_tool"] = parsed.get("tool") == expected["tool"]

    scores["correct_arguments"] = parsed.get("arguments") == expected["arguments"]

    scores["exact_match"] = parsed == expected

    return scores


# 6. Evaluate the whole dataset


def evaluate_dataset(name):

    results = []

    print(f"\n--- {name} ---")

    for i, sample in enumerate(test_data, start=1):
        question = sample["messages"][0]["content"]

        expected = json.loads(sample["messages"][1]["content"])

        result = generate_answer(question)

        scores = evaluate_answer(result["answer"], expected)

        results.append({"question": question, "expected": expected, **result, **scores})

        print(f"\nQuestion {i}: {question}")
        print("Expected:", expected)
        print("Answer:", result["answer"])
        print("Exact Match:", scores["exact_match"])

    return results


# 7. Warm up both configurations

with model.disable_adapter():
    generate_answer("مرحبا")

generate_answer("مرحبا")


# 8. Evaluate original model

with model.disable_adapter():
    before = evaluate_dataset("BEFORE TRAINING")


# 9. Evaluate fine-tuned model

after = evaluate_dataset("AFTER TRAINING")


# 10. Calculate final metrics


def summarize(results):

    total = len(results)

    metrics = {}

    for key in ["valid_json", "correct_tool", "correct_arguments", "exact_match"]:
        correct = sum(result[key] for result in results)

        metrics[key] = round(correct / total * 100, 2)

    metrics["average_latency"] = round(sum(r["time"] for r in results) / total, 3)

    metrics["tokens_per_second"] = round(
        sum(r["tokens"] for r in results) / sum(r["time"] for r in results), 2
    )

    return metrics


before_metrics = summarize(before)
after_metrics = summarize(after)

print("\n--- FINAL COMPARISON ---")

for key in before_metrics:
    print(f"{key}: {before_metrics[key]} -> {after_metrics[key]}")


# 11. Save evaluation report

report = {
    "before_training": before_metrics,
    "after_training": after_metrics,
    "before_results": before,
    "after_results": after,
}

Path("outputs").mkdir(exist_ok=True)

with open("outputs/evaluation_qlora.json", "w", encoding="utf-8") as file:
    json.dump(report, file, ensure_ascii=False, indent=4)

print("\nEvaluation saved successfully.")
