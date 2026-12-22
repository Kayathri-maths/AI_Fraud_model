import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

# Load dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

X = df.drop(columns=["Class"])
y = df["Class"]

# Original train-test split
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, random_state=42, stratify=y
)

# Split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.20, random_state=42, stratify=y_train_full
)

# Scale Time and Amount using training data only
scaler = StandardScaler()

X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])

X_val[["Time", "Amount"]] = scaler.transform(X_val[["Time", "Amount"]])

X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])


# Convert data to tensors
def to_tensor(data):
    return torch.tensor(data.values, dtype=torch.float32)


def target_tensor(data):
    return torch.tensor(data.values.reshape(-1, 1), dtype=torch.float32)


X_train_tensor = to_tensor(X_train)
X_val_tensor = to_tensor(X_val)
X_test_tensor = to_tensor(X_test)

y_train_tensor = target_tensor(y_train)


# Define neural network
class FraudDetectionNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


# Initialize model
torch.manual_seed(42)
model = FraudDetectionNetwork()

# Class weighting
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

pos_weight = torch.tensor([negative_count / positive_count], dtype=torch.float32)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
epochs = 20

for epoch in range(epochs):
    model.train()

    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")


# Get validation probabilities
model.eval()

with torch.no_grad():
    val_logits = model(X_val_tensor)
    val_probabilities = torch.sigmoid(val_logits).numpy().ravel()

y_val_true = y_val.values

# Evaluate different thresholds on validation data
thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

print("\nValidation Threshold Comparison:")
print("Threshold | Precision | Recall | F1-score")

best_threshold = 0.50
best_f1 = -1

for threshold in thresholds:
    val_predictions = (val_probabilities >= threshold).astype(int)

    precision = precision_score(y_val_true, val_predictions, zero_division=0)

    recall = recall_score(y_val_true, val_predictions, zero_division=0)

    f1 = f1_score(y_val_true, val_predictions, zero_division=0)

    print(f"{threshold:.2f}      | {precision:.4f}    | {recall:.4f} | {f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold


print("\nBest Validation Threshold:", best_threshold)
print("Best Validation F1-score:", best_f1)


# Final test evaluation using selected validation threshold
with torch.no_grad():
    test_logits = model(X_test_tensor)
    test_probabilities = torch.sigmoid(test_logits).numpy().ravel()

test_predictions = (test_probabilities >= best_threshold).astype(int)

print("\nFinal Test Results:")
print("Selected Threshold:", best_threshold)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nTest Precision:", precision_score(y_test, test_predictions, zero_division=0))

print("Test Recall:", recall_score(y_test, test_predictions, zero_division=0))

print("Test F1-score:", f1_score(y_test, test_predictions, zero_division=0))
