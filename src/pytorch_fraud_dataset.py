import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# Separate features and target
X = df.drop(columns=["Class"])
y = df["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)

# Scale Time and Amount
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])

X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

# Convert features into PyTorch tensors
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)

X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)

# Convert target into PyTorch tensors
y_train_tensor = torch.tensor(y_train.values.reshape(-1, 1), dtype=torch.float32)

y_test_tensor = torch.tensor(y_test.values.reshape(-1, 1), dtype=torch.float32)

# Display information
print("Training Tensor Shape:", X_train_tensor.shape)
print("Testing Tensor Shape:", X_test_tensor.shape)

print("Training Target Shape:", y_train_tensor.shape)
print("Testing Target Shape:", y_test_tensor.shape)

print("\nTraining Data Type:", X_train_tensor.dtype)
print("Target Data Type:", y_train_tensor.dtype)

print("\nTraining Fraud Distribution:")
print(y_train.value_counts())

print("\nTesting Fraud Distribution:")
print(y_test.value_counts())
