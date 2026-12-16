import pandas as pd
import joblib
from pathlib import Path


def load_dataset():
    """Load the cleaned transaction dataset"""

    file_path = Path("data/creditcard_cleaned.csv")

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found:  {file_path}")

    df = pd.read_csv(file_path)

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    return df


def load_model():
    """Load the saved Random Forest model."""

    model_path = Path("models/random_forest_pipeline.joblib")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)

    print("\nRandom Forest model loaded successfully.")

    return model


def extract_fraud_probabilities(probabilities):
    """Extract the probabilities of fraudulent transactions from the model's output."""

    fraud_probabilities = probabilities[:, 1]

    print("\nFraud probability summary:")
    print(pd.Series(fraud_probabilities).describe())

    return fraud_probabilities


def categorize_risk(fraud_probabilities):
    """Assign risk categories based on fraud probabilities."""

    risk_categories = []

    for probability in fraud_probabilities:
        if probability < 0.30:
            risk_categories.append("Low")
        elif probability < 0.70:
            risk_categories.append("Medium")
        else:
            risk_categories.append("High")

    risk_categories = pd.Series(risk_categories)

    print("\n--- Risk Category Distribution ---")
    print(risk_categories.value_counts())

    return risk_categories


def create_risk_dataframe(df, fraud_probabilities, risk_categories):
    """Combine actual labels, probabilities and risk categories."""

    results = df.copy()

    results["Fraud Probability"] = fraud_probabilities
    results["Risk Category"] = risk_categories

    print("\n--- Risk Analysis Sample ---")
    print(results[["Class", "Fraud Probability", "Risk Category"]].head(10))

    print("\n--- Actual Fraud Count by Risk Category ---")
    print(results.groupby("Risk Category")["Class"].agg(["count", "sum"]))

    return results


def analyze_risk_categories(results):
    """Calculate fraud percentage for each risk category."""

    risk_summary = results.groupby("Risk Category")["Class"].agg(
        Total_Transactions="count", Fraud_Count="sum"
    )

    risk_summary["Fraud_Percentage"] = (
        risk_summary["Fraud_Count"] / risk_summary["Total_Transactions"]
    ) * 100

    print("\n--- Risk Category Fraud Analysis ---")
    print(risk_summary.round(2))

    return risk_summary


def save_risk_results(results, risk_summary):
    """Save transaction risk results and category summary."""

    transaction_path = Path("reports/transaction_risk_results.csv")
    summary_path = Path("reports/risk_category_summary.csv")

    results.to_csv(transaction_path, index=False)
    risk_summary.to_csv(summary_path)

    print("\nRisk analysis files saved successfully.")
    print(f"Transaction results: {transaction_path}")
    print(f"Risk summary: {summary_path}")


def main():
    df = load_dataset()

    X = df.drop(columns=["Class"])

    model = load_model()

    probabilities = model.predict_proba(X)

    print("\nPrediction probabilities shape:", probabilities.shape)

    print("\nFirst 5 prediction probabilities:")
    print(probabilities[:5])

    fraud_probabilities = extract_fraud_probabilities(probabilities)

    risk_categories = categorize_risk(fraud_probabilities)

    results = create_risk_dataframe(df, fraud_probabilities, risk_categories)

    risk_summary = analyze_risk_categories(results)

    save_risk_results(results, risk_summary)


if __name__ == "__main__":
    main()
