import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

print("Dataset shape:", df.shape)
print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nClass distribution:")
print(y.value_counts())

# create stratified K-fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Scale only Time and Amount
preprocessor = ColumnTransformer(
    transformers=[("scalar", StandardScaler(), ["Time", "Amount"])],
    remainder="passthrough",
)

# create machine learning pipeline
pipeline = Pipeline(
    [
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ]
)

# evaluate model using cross-validation
scores = cross_val_score(pipeline, X, y, cv=skf, scoring="f1", n_jobs=-1)

# display fold results
print("\n5-Fold Cross-Validation F1 Scores:")

for i, score in enumerate(scores, start=1):
    print(f"Fold {i}: {score:.4f}")

# Calculate average F1 score
print("\nAverage F1 Score:", scores.mean())
