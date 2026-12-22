import json
from pathlib import Path
from transformers import AutoTokenizer

MODEL_PATH = "models/qwen2.5-0.5b-instruct"

MAX_LENGTH = 128

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)


def tokenize_sample(sample):

    messages = sample["messages"]

    # User prompt
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False
    )

    # Complete conversation
    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, return_dict=False
    )

    prompt_length = len(prompt_ids)

    # Verify that the prompt matches
    if input_ids[:prompt_length] != prompt_ids:
        raise ValueError("Chat template mismatch")

    if len(input_ids) > MAX_LENGTH:
        raise ValueError("Sample is too long")

    # Create labels
    labels = [-100] * prompt_length + input_ids[prompt_length:]

    # Attention mask
    attention_mask = [1] * len(input_ids)

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


output_dir = Path("datasets_v2/tokenized")
output_dir.mkdir(parents=True, exist_ok=True)

for split in ["train", "validation", "test"]:
    source = Path(f"datasets_v2/{split}.jsonl")

    with source.open(encoding="utf-8") as file:
        samples = [json.loads(line) for line in file if line.strip()]

    tokenized_samples = [tokenize_sample(sample) for sample in samples]

    output_path = output_dir / f"{split}.jsonl"

    with output_path.open("w", encoding="utf-8") as file:
        for sample in tokenized_samples:
            file.write(json.dumps(sample) + "\n")

    lengths = [len(s["input_ids"]) for s in tokenized_samples]

    print(f"\n--- {split.upper()} ---")
    print("Samples:", len(tokenized_samples))
    print("Max Tokens:", max(lengths))
    print("Average Tokens:", sum(lengths) / len(lengths))

    if split == "train":
        first = tokenized_samples[0]

        print("\nInput IDs:")
        print(first["input_ids"])

        print("\nLabels:")
        print(first["labels"])

        target_tokens = [token for token in first["labels"] if token != -100]

        print("\nTraining Target:")
        print(tokenizer.decode(target_tokens))

print("\nTokenization completed.")
