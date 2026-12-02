import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    recall_score,
    confusion_matrix,
)

# load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# create random forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
)

# create pipeline
pipeline = Pipeline([("Classifier", model)])

# train pipeline
pipeline.fit(X_train, y_train)

# evealuate pipeline
predictions = pipeline.predict(X_test)

print("Random Forest Pipeline Results")
print("Precision:", precision_score(y_test, predictions))
print("Recall:", recall_score(y_test, predictions))
print("F1 Score:", f1_score(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# create models directory
Path("models").mkdir(parents=True, exist_ok=True)

# save trained pipeline
joblib.dump(pipeline, "models/random_forest_pipeline.joblib")

print("\nModel pipeline saved successfully!")
