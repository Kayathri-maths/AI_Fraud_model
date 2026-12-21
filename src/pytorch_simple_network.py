import torch
import torch.nn as nn


# Create a simple neural network
class SimpleNeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer1 = nn.Linear(3, 4)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(4, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x


# Create model
model = SimpleNeuralNetwork()

# Sample input with 3 features
sample_input = torch.tensor([[1.0, 2.0, 3.0]])

# Generate prediction
prediction = model(sample_input)

print("Model Architecture: ")
print(model)

print("\nInput:", sample_input)
print("Prediction:", prediction)
print("Prediction Shape:", prediction.shape)
