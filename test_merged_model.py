import torch
import time

from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

MODEL_PATH = "outputs/amrbit-ai-merged"

device = "cuda" if torch.cuda.is_available() else "cpu"

dtype = torch.float16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH, local_files_only=True, fix_mistral_regex=False
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=dtype, local_files_only=True, attn_implementation="eager"
).to(device)

model.eval()

print("AMRBIT AI Ready")
print("Device:", device)

while True:
    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    messages = [{"role": "user", "content": f"صنف الطلب التالي: {question}"}]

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

    tokens = output[0, inputs["input_ids"].shape[1] :]

    answer = tokenizer.decode(tokens, skip_special_tokens=True)

    print("AMRBIT AI:", answer)
    print("Time:", round(elapsed, 3))
    print("Output Tokens:", len(tokens))
