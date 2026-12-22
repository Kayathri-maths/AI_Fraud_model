import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# Load dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

X = df.drop(columns=["Class"])
y = df["Class"]

# Same 75:25 split for both models
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)

# Scale Time and Amount using training data only
scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])

X_test_scaled[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

# =====================================
# 1. RANDOM FOREST
# =====================================

print("\nTraining Random Forest...")

rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

rf_model.fit(X_train, y_train)

rf_probabilities = rf_model.predict_proba(X_test)[:, 1]

rf_predictions = (rf_probabilities >= 0.50).astype(int)


# =====================================
# 2. PYTORCH NEURAL NETWORK
# =====================================

print("\nTraining PyTorch Neural Network...")

X_train_tensor = torch.tensor(X_train_scaled.values, dtype=torch.float32)

X_test_tensor = torch.tensor(X_test_scaled.values, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train.values.reshape(-1, 1), dtype=torch.float32)


class FraudDetectionNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


model = FraudDetectionNetwork()

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

pos_weight = torch.tensor([negative_count / positive_count], dtype=torch.float32)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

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


# PyTorch predictions
model.eval()

with torch.no_grad():
    logits = model(X_test_tensor)

    probabilities = torch.sigmoid(logits).numpy().ravel()

# Use threshold selected in validation experiment
pytorch_threshold = 0.80

pytorch_predictions = (probabilities >= pytorch_threshold).astype(int)


# =====================================
# 3. MODEL COMPARISON
# =====================================


def evaluate_model(name, y_true, predictions):

    print(f"\n{name}")
    print("-" * 40)

    print("Accuracy:", accuracy_score(y_true, predictions))

    print("Precision:", precision_score(y_true, predictions, zero_division=0))

    print("Recall:", recall_score(y_true, predictions, zero_division=0))

    print("F1-score:", f1_score(y_true, predictions, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true, predictions, target_names=["Legitimate", "Fraud"], zero_division=0
        )
    )


evaluate_model("RANDOM FOREST", y_test, rf_predictions)

evaluate_model("PYTORCH NEURAL NETWORK", y_test, pytorch_predictions)


# Save comparison results
results = pd.DataFrame(
    [
        {
            "Model": "Random Forest",
            "Threshold": 0.50,
            "Accuracy": accuracy_score(y_test, rf_predictions),
            "Precision": precision_score(y_test, rf_predictions),
            "Recall": recall_score(y_test, rf_predictions),
            "F1 Score": f1_score(y_test, rf_predictions),
        },
        {
            "Model": "PyTorch Neural Network",
            "Threshold": pytorch_threshold,
            "Accuracy": accuracy_score(y_test, pytorch_predictions),
            "Precision": precision_score(y_test, pytorch_predictions),
            "Recall": recall_score(y_test, pytorch_predictions),
            "F1 Score": f1_score(y_test, pytorch_predictions),
        },
    ]
)

print("\nFINAL MODEL COMPARISON")
print(results.to_string(index=False))

results.to_csv("reports/pytorch_random_forest_comparison.csv", index=False)

print("\nComparison saved successfully.")
