from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


# Load saved Random Forest pipeline
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "random_forest_pipeline.joblib"

model = joblib.load(MODEL_PATH)

# Access Random Forest classifier
rf_model = model.named_steps["Classifier"]

# Preserve the exact training feature order
FEATURE_NAMES = list(model.feature_names_in_)

# Initialize SHAP explainer once
explainer = shap.TreeExplainer(rf_model)


def calculate_shap_values(transaction):
    """Calculate SHAP contributions for the fraud class."""

    shap_values = explainer.shap_values(transaction)

    if isinstance(shap_values, list):
        contributions = shap_values[1][0]

    elif len(shap_values.shape) == 3:
        contributions = shap_values[0, :, 1]

    else:
        contributions = shap_values[0]

    return np.asarray(contributions)


def generate_risk_response(transaction, transaction_id):
    """Generate prediction, probability and risk category."""

    prediction = int(model.predict(transaction)[0])

    probabilities = model.predict_proba(transaction)[0]
    fraud_index = list(model.classes_).index(1)

    fraud_probability = float(probabilities[fraud_index])

    risk_score = round(fraud_probability * 100, 2)

    if risk_score < 30:
        risk_category = "Low"
    elif risk_score < 70:
        risk_category = "Medium"
    else:
        risk_category = "High"

    return {
        "transaction_id": transaction_id,
        "predicted_class": prediction,
        "status": "Fraud" if prediction == 1 else "Legitimate",
        "fraud_probability": round(fraud_probability, 6),
        "risk_score": risk_score,
        "risk_category": risk_category,
    }


def get_top_risk_factors(transaction, top_n=5):
    """Return the strongest SHAP feature contributions."""

    contributions = calculate_shap_values(transaction)

    explanation = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "feature_value": transaction.iloc[0].values,
            "contribution": contributions,
        }
    )

    explanation["absolute_contribution"] = explanation["contribution"].abs()

    explanation = explanation.sort_values(
        by="absolute_contribution",
        ascending=False,
    )

    return [
        {
            "feature": row["feature"],
            "feature_value": float(row["feature_value"]),
            "contribution": float(row["contribution"]),
        }
        for _, row in explanation.head(top_n).iterrows()
    ]


def analyze_transaction(transaction, transaction_id):
    """Generate complete transaction risk explanation."""

    response = generate_risk_response(
        transaction,
        transaction_id,
    )

    response["top_risk_factors"] = get_top_risk_factors(
        transaction,
        top_n=5,
    )

    return response
