import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/random_forest_pipeline.joblib")

# Load dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# Select features
X = df.drop("Class", axis=1)

# Select five transactions
sample = X.head(5)

# Predict classes
predictions = model.predict(sample)

# Predict probabilities
probabilities = model.predict_proba(sample)

# Display results
for i in range(len(predictions)):
    result = "Fraud" if predictions[i] == 1 else "Legitimate"

    fraud_probability = probabilities[i][1] * 100

    print(f"\nTransaction {i + 1}")
    print("Prediction:", result)
    print(f"Fraud Probability: {fraud_probability:.2f}%")
