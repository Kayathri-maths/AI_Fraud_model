import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale Time and Amount
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])

X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Training fraud cases:", sum(y_train))
print("Testing fraud cases:", sum(y_test))

# Create L1 Logistic Regression model
l1_model = LogisticRegression(l1_ratio=1.0, solver="liblinear", max_iter=1000)

# Train L1 model
l1_model.fit(X_train, y_train)
l1_pred = l1_model.predict(X_test)


# Create L2 Logistic Regression model
l2_model = LogisticRegression(l1_ratio=0.0, solver="lbfgs", max_iter=1000)

# Train L2 model
l2_model.fit(X_train, y_train)
l2_pred = l2_model.predict(X_test)

print("\nL1 and L2 models trained successfully!")

# Calculate L1 metrics
l1_accuracy = accuracy_score(y_test, l1_pred)
l1_precision = precision_score(y_test, l1_pred)
l1_recall = recall_score(y_test, l1_pred)
l1_f1 = f1_score(y_test, l1_pred)

# Calculate L2 metrics
l2_accuracy = accuracy_score(y_test, l2_pred)
l2_precision = precision_score(y_test, l2_pred)
l2_recall = recall_score(y_test, l2_pred)
l2_f1 = f1_score(y_test, l2_pred)

# Display comparison
comparison = pd.DataFrame(
    {
        "Model": ["L1 Regularization", "L2 Regularization"],
        "Accuracy": [l1_accuracy, l2_accuracy],
        "Precision": [l1_precision, l2_precision],
        "Recall": [l1_recall, l2_recall],
        "F1 Score": [l1_f1, l2_f1],
    }
)

print("\nRegularization Model Comparison")
print(comparison.to_string(index=False))

# Compare model coefficients
l1_zero_coefficients = sum(l1_model.coef_[0] == 0)
l2_zero_coefficients = sum(l2_model.coef_[0] == 0)

print("\nCoefficient Analysis")
print("--------------------")
print("Total features:", X_train.shape[1])
print("L1 zero coefficients:", l1_zero_coefficients)
print("L2 zero coefficients:", l2_zero_coefficients)
