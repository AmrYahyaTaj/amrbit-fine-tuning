import json

with open("outputs/amrbit-lora_v2/training_log.json", encoding="utf-8") as file:
    history = json.load(file)

for epoch in history:
    train = epoch["train_loss"]
    val = epoch["validation_loss"]

    print("Epoch:", epoch["epoch"])
    print("Training Loss:", train)
    print("Validation Loss:", val)
    print("Loss Gap:", round(val - train, 6))
    print("-" * 40)

best = min(history, key=lambda x: x["validation_loss"])

print("Best Epoch:", best["epoch"])
print("Best Validation Loss:", best["validation_loss"])
