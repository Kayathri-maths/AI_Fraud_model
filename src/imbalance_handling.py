import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Load dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale only Time and Amount
preprocessor = ColumnTransformer(
    transformers=[("scaler", StandardScaler(), ["Time", "Amount"])],
    remainder="passthrough",
)

# Create two models
models = {
    "Baseline Logistic Regression": LogisticRegression(max_iter=1000),
    "Balanced Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced"
    ),
}

# Train and evaluate
for name, model in models.items():
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", model)])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    print("\n", "=" * 50)
    print(name)
    print("=" * 50)

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions))
    print("Recall:", recall_score(y_test, predictions))
    print("F1 Score:", f1_score(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
