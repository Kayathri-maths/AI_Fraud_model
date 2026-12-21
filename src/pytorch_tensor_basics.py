import torch

# Create a tensor
x = torch.tensor([10.0, 20.0, 30.0])

print("Tensor:", x)
print("Shape:", x.shape)
print("Data Type:", x.dtype)

# Basic mathematical operations
print("\nAddition:", x + 5)
print("Multiplication:", x * 2)

# Create a 2D tensor
matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

print("\n2D Tensor:")
print(matrix)

print("Matrix Shape:", matrix.shape)
