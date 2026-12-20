import joblib
import shap
import pandas as pd

# Load dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# Seperate features and target
X = df.drop(columns=["Class"])
y = df["Class"]

# Load trained model
model = joblib.load("models/random_forest_pipeline.joblib")

# Access Random Forest classifier
rf_model = model.named_steps["Classifier"]

# Create SHAP explainer
explainer = shap.TreeExplainer(rf_model)

print("FinSight AI Risk Explanation System")
print("Model loaded successfully!")
print("SHAP explainer initialized successfully!")
print("Dataset shape:", X.shape)


def generate_risk_response(transaction, transaction_id="TXN001"):
    # Get prediction
    prediction = int(model.predict(transaction)[0])

    # Get fraud probability
    fraud_probability = float(model.predict_proba(transaction)[0][1])

    # Convert probability into risk score
    risk_score = round(fraud_probability * 100, 2)

    # Assign risk category
    if risk_score < 30:
        risk_category = "Low"
    elif risk_score < 70:
        risk_category = "Medium"
    else:
        risk_category = "High"

    # Return basic risk information
    return {
        "transaction_id": transaction_id,
        "fraud_probability": round(fraud_probability, 4),
        "risk_score": risk_score,
        "risk_category": risk_category,
        "predicted_class": prediction,
    }


print("\nRisk scoring function created successfully!")


def get_top_risk_factors(transaction, top_n=5):
    # Calculate SHAP values
    shap_values = explainer.shap_values(transaction)

    # Extract fraud-class SHAP values
    if isinstance(shap_values, list):
        contributions = shap_values[1][0]
    elif len(shap_values.shape) == 3:
        contributions = shap_values[0, :, 1]
    else:
        contributions = shap_values[0]

    # Create feature contribution table
    explanation = pd.DataFrame(
        {
            "feature": X.columns,
            "feature_value": transaction.iloc[0].values,
            "contribution": contributions,
        }
    )

    # Sort by absolute contribution
    explanation["absolute_contribution"] = explanation["contribution"].abs()

    explanation = explanation.sort_values(by="absolute_contribution", ascending=False)

    # Return top contributing features
    return explanation.head(top_n)[
        ["feature", "feature_value", "contribution"]
    ].to_dict(orient="records")


print("SHAP risk factor function created successfully!")


def analyze_transaction(transaction, transaction_id="TXN001"):
    # Generate risk score and prediction
    response = generate_risk_response(transaction, transaction_id)

    # Add SHAP explanations
    response["top_risk_factors"] = get_top_risk_factors(transaction, top_n=5)

    return response


# Test using an actual fraud transaction
fraud_index = y[y == 1].index[0]
sample_transaction = X.loc[[fraud_index]]

# Generate complete response
result = analyze_transaction(sample_transaction, transaction_id="FRAUD_TEST_001")

# Display JSON response
import json

print("\n--- FinSight AI Risk Analysis Response ---")
print(json.dumps(result, indent=4))
