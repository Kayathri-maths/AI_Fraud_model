import torch

# Initial weight
weight = torch.tensor(2.0, requires_grad=True)

# Target value
target = torch.tensor(10.0)

# Learning rate
learning_rate = 0.01

# Forward calculation
prediction = weight * 3

# Calculate loss
loss = (prediction - target) ** 2

# Calculate gradient
loss.backward()

print("Initial Weight:", weight.item())
print("Prediction:", prediction.item())
print("Loss:", loss.item())
print("Gradient:", weight.grad.item())

# Update weight
with torch.no_grad():
    weight -= learning_rate * weight.grad

print("\nUpdated Weight:", weight.item())
