from pathlib import Path

import joblib
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

from pytorch_fraud_model import FraudDetectionNetwork


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "creditcard_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


# Load dataset
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"]

feature_names = list(X.columns)


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)


# Scale Time and Amount
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])

X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])


# Convert to tensors
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)

X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train.values.reshape(-1, 1), dtype=torch.float32)

y_test_tensor = torch.tensor(y_test.values.reshape(-1, 1), dtype=torch.float32)


# Initialize model
model = FraudDetectionNetwork()


# Calculate class weight using training data
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

pos_weight = torch.tensor([negative_count / positive_count], dtype=torch.float32)


# Loss and optimizer
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=0.001)


# Train model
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


# Evaluate model
model.eval()

with torch.no_grad():
    test_outputs = model(X_test_tensor)
    probabilities = torch.sigmoid(test_outputs)
    predictions = (probabilities >= 0.5).int()


# Convert tensors to arrays
y_true = y_test_tensor.numpy()
y_pred = predictions.numpy()


print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_true, y_pred, target_names=["Legitimate", "Fraud"], zero_division=0
    )
)


# Save trained model weights
torch.save(model.state_dict(), MODEL_DIR / "pytorch_fraud_model.pth")


# Save fitted scaler
joblib.dump(scaler, MODEL_DIR / "pytorch_scaler.joblib")


# Save feature order
joblib.dump(feature_names, MODEL_DIR / "pytorch_feature_names.joblib")


print("\nModel artifacts saved successfully!")
