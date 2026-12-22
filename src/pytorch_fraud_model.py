import torch
import torch.nn as nn


# Neural network architecture
class FraudDetectionNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


# Initialize model
model = FraudDetectionNetwork()

# Display architecture
print("Fraud Detection Neural Network:")
print(model)

# Test with sample input
sample_input = torch.randn(1, 30)

output = model(sample_input)

print("\nSample Input Shape:", sample_input.shape)
print("Model Output:", output)
print("Output Shape:", output.shape)
