import torch
import torch.nn as nn
import torch.optim as optim

# Training dataset
X = torch.tensor(
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [2.0, 1.0, 1.0],
        [1.0, 2.0, 1.0],
    ]
)

# Target outputs
y = torch.tensor([[0.0], [0.0], [0.0], [1.0], [1.0], [1.0]])


# Neural network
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


# Initial model
model = SimpleNeuralNetwork()

# Loss function
criterion = nn.BCEWithLogitsLoss()

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop
epochs = 500

for epoch in range(epochs):
    # Forward propagation
    outputs = model(X)

    # Calculate loss
    loss = criterion(outputs, y)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")

# Test predictions
with torch.no_grad():
    predictions = torch.sigmoid(model(X))
    predicted_classes = (predictions >= 0.5).float()

print("\nPredicted Probabilities:")
print(predictions)

print("\nPredicted Classes:")
print(predicted_classes)

print("\nActual Classes:")
print(y)
