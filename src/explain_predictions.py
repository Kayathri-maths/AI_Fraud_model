import joblib
import shap
import pandas as pd

# Load dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# Separate input features and target
X = df.drop(columns=["Class"])
y = df["Class"]

# Load saved model
model = joblib.load("models/random_forest_pipeline.joblib")

# Access Random Forest classifier inside pipeline
rf_model = model.named_steps["Classifier"]

# Create SHAP explainer
explainer = shap.TreeExplainer(rf_model)

print("SHAP explainer created successfully!")
print("Model:", type(rf_model))

# Select one transaction
transaction = X.iloc[[0]]

# Get model prediction
prediction = model.predict(transaction)[0]

# Get fraud probability
fraud_probability = model.predict_proba(transaction)[0][1]

# Calculate SHAP values
shap_values = explainer.shap_values(transaction)

# Extract fraud-class SHAP values
if isinstance(shap_values, list):
    fraud_shap_values = shap_values[1][0]
elif len(shap_values.shape) == 3:
    fraud_shap_values = shap_values[0, :, 1]
else:
    fraud_shap_values = shap_values[0]

# Create feature contribution table
explanation = pd.DataFrame(
    {
        "Feature": X.columns,
        "Feature Value": transaction.iloc[0].values,
        "SHAP value": fraud_shap_values,
    }
)

# Short by strongest contribution
explanation["Absolute SHAP"] = explanation["SHAP value"].abs()
explanation = explanation.sort_values(by="Absolute SHAP", ascending=False)

print("\n--- Individual Transaction Explanation ---")
print("Predicted Class:", prediction)
print("Fraud Probability:", round(fraud_probability * 100, 4), "%")

print("\nTop 10 Contributing Features:")
print(explanation.head(10).to_string(index=False))

# Find the first actual fraud transaction
fraud_index = y[y == 1].index[0]

# Select that transaction
fraud_transaction = X.loc[[fraud_index]]

# Predict fraud probability
fraud_prediction = model.predict(fraud_transaction)[0]
fraud_probability = model.predict_proba(fraud_transaction)[0][1]

# Calculate SHAP values
fraud_shap_values = explainer.shap_values(fraud_transaction)

if isinstance(fraud_shap_values, list):
    fraud_contributions = fraud_shap_values[1][0]
elif len(fraud_shap_values.shape) == 3:
    fraud_contributions = fraud_shap_values[0, :, 1]
else:
    fraud_contributions = fraud_shap_values[0]


# Display feature contributions
fraud_explanation = pd.DataFrame(
    {
        "Feature": X.columns,
        "Feature Value": fraud_transaction.iloc[0].values,
        "SHAP Value": fraud_contributions,
    }
)

fraud_explanation["Absolute SHAP"] = fraud_explanation["SHAP Value"].abs()

fraud_explanation = fraud_explanation.sort_values(by="Absolute SHAP", ascending=False)

print("\n--- Actual Fraud Transaction Explanation ---")
print("Actual Class:", y.loc[fraud_index])
print("Predicted Class:", fraud_prediction)
print("Fraud Probability:", round(fraud_probability * 100, 4), "%")

print("\nTop 10 Fraud Contributing Features:")
print(fraud_explanation.head(10).to_string(index=False))
