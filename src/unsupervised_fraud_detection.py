import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, classification_report
import joblib


def load_dataset():
    """Load the cleaned transaction dataset."""
    file_path = Path("data/creditcard_cleaned.csv")

    if not file_path.exists():
        raise FileNotFoundError(f"The dataset file {file_path} does not exist.")

    df = pd.read_csv(file_path)
    print("Dataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")
    return df


def prepare_features(df):
    """Prepare transactions features for Isolation Forest."""

    X = df.drop(columns=["Class"])
    y = df["Class"]

    print("\nFeature dataset shape:", X.shape)
    print("Actual labels shape:", y.shape)

    return X, y


def train_isolation_forest(X):
    """Train an Isolation Forest anomaly detection model."""

    model = IsolationForest(
        n_estimators=100, contamination=0.0017, random_state=42, n_jobs=-1
    )

    model.fit(X)

    print("\nIsolation Forest training completed.")

    return model


def predict_anomalies(model, X):
    """Predict normal and anomalies transactions."""

    predictions = model.predict(X)

    anomaly_predictions = pd.Series(predictions).map({1: 0, -1: 1})

    print("\n--- Anomaly Prediction results ---")
    print(
        anomaly_predictions.value_counts().rename(
            {0: "Normal transactions", 1: "Anomalous transactions"}
        )
    )

    return anomaly_predictions


def evaluate_model(y, anomaly_predictions):
    """Evaluate Isolation Forest predictions."""

    cm = confusion_matrix(y, anomaly_predictions)

    print("\n--- Confusion Matrix ---")
    print(cm)

    print("\n--- Classification Report ---")
    print(
        classification_report(
            y,
            anomaly_predictions,
            target_names=["Legitimate", "Fraud"],
            zero_division=0,
        )
    )


def save_model(model):
    """Save the trained Isolation Forest model to a file."""

    model_path = Path("models/isolation_forest_model.joblib")

    joblib.dump(model, model_path)

    print(f"\nModel saved to {model_path}")


def main():
    df = load_dataset()

    print("\nDataset columns:")
    print(df.columns.tolist())

    X, y = prepare_features(df)

    model = train_isolation_forest(X)

    anomaly_predictions = predict_anomalies(model, X)

    evaluate_model(y, anomaly_predictions)

    save_model(model)


if __name__ == "__main__":
    main()
