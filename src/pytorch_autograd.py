import torch

# Create a variable that tracks gradients
x = torch.tensor(3.0, requires_grad=True)

# Perform mathematical operation
y = x**2

# calculate gradient
y.backward()

print("Input x:", x.item())
print("Output y:", y.item())
print("Gradient:", x.grad.item())
