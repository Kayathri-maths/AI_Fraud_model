import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def load_dataset():
    """Load the cleaned transaction dataset."""
    file_path = Path("data/creditcard_cleaned.csv")

    if not file_path.exists():
        raise FileNotFoundError(f"The dataset file {file_path} does not exist.")

    df = pd.read_csv(file_path)
    print("Dataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")
    return df


def analyze_feature_patterns(df):
    """Compare selected feature values between transaction classes."""

    selected_features = ["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10"]

    feature_analysis = df.groupby("Class")[selected_features].mean().T

    feature_analysis.columns = ["Legitimate Average", "Fraud Average"]

    feature_analysis["Difference"] = (
        feature_analysis["Fraud Average"] - feature_analysis["Legitimate Average"]
    )

    print("\n---Feature Pattern Analysis---")
    print(feature_analysis.round(4))
    return feature_analysis


def visualize_feature_patterns(feature_analysis):
    """Create a chart comparing legitimate and fraud averages."""

    feature_analysis[["Legitimate Average", "Fraud Average"]].plot(
        kind="bar",
        figsize=(12, 6),
    )

    plt.title("Feature Comparison: Legitimate vs Fraud Transactions")
    plt.xlabel("Features")
    plt.ylabel("Average Value")
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()

    output_path = Path("reports/suspicious_feature_analysis.png")
    plt.savefig(output_path)

    print(f"Feature comparison chart saved to {output_path}")

    plt.show()
    plt.close()


def rank_suspicious_features(feature_analysis):
    """Rank features based on the difference between transaction classes."""

    feature_analysis["Absolute Difference"] = feature_analysis["Difference"].abs()

    ranked_features = feature_analysis.sort_values(
        by="Absolute Difference", ascending=False
    )

    print("\n--- Suspicious Feature Ranking ---")
    print(ranked_features[["Difference", "Absolute Difference"]].round(4))

    return ranked_features


def save_feature_ranking(ranked_features):
    """Save ranked suspicious features to a CSV file."""

    output_path = Path("reports/suspicious_feature_ranking.csv")

    ranked_features.to_csv(output_path)

    print(f"\nFeature ranking saved to {output_path}")


def main():
    df = load_dataset()

    print("\nFirst five transactions:")
    print(df.head())
    feature_analysis = analyze_feature_patterns(df)
    visualize_feature_patterns(feature_analysis)
    print("\nStarting feature ranking...")
    ranked_features = rank_suspicious_features(feature_analysis)
    print("\nFeature ranking completed!")
    save_feature_ranking(ranked_features)


if __name__ == "__main__":
    main()
