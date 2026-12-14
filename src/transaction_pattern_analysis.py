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


def analyze_transaction_amount(df):
    """Analyze transaction amounts by fraud class."""

    print("\n--- Transaction Amount Statistics ---")

    legitimate = df[df["Class"] == 0]
    fraud = df[df["Class"] == 1]

    print("\nLegitimate Transactions:")
    print(legitimate["Amount"].describe())

    print("\nFraudulent Transactions:")
    print(fraud["Amount"].describe())

    bins = [0, 50, 200, 500, float("inf")]
    labels = ["Low", "Medium", "High", "Very High"]

    df["Amount_Group"] = pd.cut(
        df["Amount"], bins=bins, labels=labels, include_lowest=True
    )

    grouped_data = (
        df.groupby(
            ["Amount_Group", "Class"],
            observed=False,
        )
        .size()
        .unstack(fill_value=0)
    )

    group_totals = grouped_data.sum(axis=1)

    fraud_percentage = (grouped_data[1] / group_totals) * 100

    amount_analysis = pd.DataFrame(
        {
            "Total Transactions": group_totals,
            "Fraud Transactions": grouped_data[1],
            "Fraud Percentage": fraud_percentage,
        }
    )

    print("\n--- Fraud percentage by amount group ---")
    print(amount_analysis.round(3))

    return amount_analysis


def analyze_transaction_time(df):
    """Analyze fraud percentage by transaction hour."""

    print("\n--- Hourly Transaction Analysis --")

    df["Hour"] = (df["Time"] // 3600) % 24

    hourly_data = df.groupby(["Hour", "Class"]).size().unstack(fill_value=0)

    hourly_totals = hourly_data.sum(axis=1)

    hourly_fraud_percentage = (hourly_data[1] / hourly_totals) * 100

    hourly_analysis = pd.DataFrame(
        {
            "Total Transactions": hourly_totals,
            "Fraud Transactions": hourly_data[1],
            "Fraud Percentage": hourly_fraud_percentage,
        }
    )

    print("\n--- Fraud percentage by hour ---")
    print(hourly_analysis.round(3))

    return hourly_analysis


def create_hourly_chart(hourly_analysis):
    """Create and save the hourly fraud percentage chart."""

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))

    plt.bar(hourly_analysis.index, hourly_analysis["Fraud Percentage"])

    plt.title("Fraud Percentage by Transaction Hour")
    plt.xlabel("Hour of the Day")
    plt.ylabel("Fraud Percentage (%)")
    plt.xticks(range(24))
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output_path = reports_dir / "hourly_fraud_percentage.png"
    plt.savefig(output_path, dpi=300)
    plt.show()

    print(f"\nChart saved successfully at {output_path}.")


def main():
    """Run the complete transaction pattern analysis."""
    df = load_dataset()
    amount_analysis = analyze_transaction_amount(df)
    hourly_analysis = analyze_transaction_time(df)
    create_hourly_chart(hourly_analysis)

    print("\n--- Analysis Complete ---")


if __name__ == "__main__":
    main()
