import torch
from torch import nn

torch.manual_seed(42)

# 1. Training dataset
X = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0]])

Y = torch.tensor([[1.0], [3.0], [5.0], [7.0], [9.0]])

# 2. Create model
model = nn.Linear(1, 1)

# 3. Loss function
loss_fn = nn.MSELoss()

# 4. Optimizer
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

# Before training
print("Before Training:")
print("Weight:", model.weight.item())
print("Bias:", model.bias.item())

# 5. Training loop
for epoch in range(300):
    # Forward pass
    prediction = model(X)

    # Calculate loss
    loss = loss_fn(prediction, Y)

    # Reset gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch: {epoch + 1} | Loss: {loss.item():.6f}")

# 6. After training
print("\nAfter Training:")
print("Weight:", model.weight.item())
print("Bias:", model.bias.item())

# 7. Inference
model.eval()

with torch.no_grad():
    test = torch.tensor([[10.0]])

    result = model(test)

    print("\nInput:", test.item())
    print("Prediction:", result.item())

# 8. Save trained model
torch.save(model.state_dict(), "trained_model.pth")

print("\nModel saved successfully.")
