import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# Load the cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# Separate features and target
X = df.drop(columns=["Class"])
y = df["Class"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Create Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)

print("Random Forest model created successfully!")

# Train the Random Forest model
print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

# make predictions
y_pred = model.predict(X_test)

print("Predictions completed!")

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Display results
print("\nRandom Forest Evaluation Results")
print("--------------------------------")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# compare all three models

comparison = pd.DataFrame(
    {
        "Model": ["Logistic Regression", "Decision Tree", "Random Forest"],
        "Accuracy": [0.9991, 0.9990, accuracy],
        "Precision": [0.8485, 0.7204, precision],
        "Recall": [0.5895, 0.7053, recall],
        "F1 Score": [0.6957, 0.7128, f1],
    }
)

print("\nModel Comparison")
print(comparison.to_string(index=False))

# calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()

print("\nRandom Forest Confusion Matrix")
print(cm)

print("\nError Analysis")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# create prediction result
results = X_test.copy()

results["Actual"] = y_test
results["Predicted"] = y_pred

# find false positive transactions
false_positives = results[(results["Actual"] == 0) & (results["Predicted"] == 1)]

# find false negative transactions
false_negatives = results[(results["Actual"] == 1) & (results["Predicted"] == 0)]

print("\nFalse Positive Transactions:")
print(false_positives[["Amount", "Time", "Actual", "Predicted"]])

print("\nFalse Negative Transactions:")
print(false_negatives[["Amount", "Time", "Actual", "Predicted"]])

# calculate error percentages
total_transactions = len(y_test)

fp_percentage = (fp / total_transactions) * 100
fn_percentage = (fn / total_transactions) * 100

print("\nError Percentages")
print("-----------------")
print("Total transactions:", total_transactions)
print("False Positive percentage:", fp_percentage, "%")
print("False Negative percentage:", fn_percentage, "%")

# calculate missed fraud percentage
total_actual_fraud = fn + tp

missed_fraud_percentage = (fn / total_actual_fraud) * 100

print("Missed Fraud percentage:", missed_fraud_percentage, "%")
