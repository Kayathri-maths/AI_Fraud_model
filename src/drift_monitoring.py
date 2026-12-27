from pathlib import Path

import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


BASE_DIR = Path(__file__).resolve().parents[1]
# DATASET_PATH = BASE_DIR / "data" / "creditcard_cleaned.csv"
DATASET_PATH = BASE_DIR / "data" / "drift_reference.csv"
REPORT_DIR = BASE_DIR / "reports"

# Monitoring configuration
PSI_THRESHOLD = 0.20
KS_PVALUE_THRESHOLD = 0.05
MIN_REFERENCE_SAMPLES = 100
MIN_CURRENT_SAMPLES = 100

# Load reference training data
reference_df = pd.read_csv(DATASET_PATH)

# Keep only model input features
FEATURE_NAMES = [column for column in reference_df.columns if column != "Class"]

reference_df = reference_df[FEATURE_NAMES].copy()


def calculate_psi(reference, current, bins=10):
    """Calculate Population Stability Index."""

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) == 0 or len(current) == 0:
        return None

    breakpoints = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))

    if len(breakpoints) < 2:
        return 0.0

    # Ensure current values outside reference range are included
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    reference_counts, _ = np.histogram(reference, bins=breakpoints)

    current_counts, _ = np.histogram(current, bins=breakpoints)

    reference_pct = reference_counts / len(reference)
    current_pct = current_counts / len(current)

    epsilon = 1e-6

    reference_pct = np.clip(reference_pct, epsilon, None)
    current_pct = np.clip(current_pct, epsilon, None)

    psi = np.sum((current_pct - reference_pct) * np.log(current_pct / reference_pct))

    return float(psi)


def monitor_feature(reference, current):
    """Compare one feature's reference and current distributions."""

    reference = pd.Series(reference).dropna().to_numpy()
    current = pd.Series(current).dropna().to_numpy()

    if len(reference) < MIN_REFERENCE_SAMPLES or len(current) < MIN_CURRENT_SAMPLES:
        return {
            "status": "INSUFFICIENT_DATA",
            "reference_samples": int(len(reference)),
            "current_samples": int(len(current)),
            "ks_statistic": None,
            "ks_pvalue": None,
            "psi": None,
            "drift_detected": None,
        }

    ks_result = ks_2samp(reference, current)

    psi = calculate_psi(reference, current)

    drift_detected = ks_result.pvalue < KS_PVALUE_THRESHOLD and psi >= PSI_THRESHOLD

    return {
        "status": "DRIFT_DETECTED" if drift_detected else "NO_DRIFT_DETECTED",
        "reference_samples": int(len(reference)),
        "current_samples": int(len(current)),
        "ks_statistic": round(float(ks_result.statistic), 6),
        "ks_pvalue": float(ks_result.pvalue),
        "psi": round(psi, 6),
        "drift_detected": bool(drift_detected),
    }


def monitor_data_drift(current_df):
    """Monitor drift across all model input features."""

    missing_features = [
        feature for feature in FEATURE_NAMES if feature not in current_df.columns
    ]

    if missing_features:
        raise ValueError(f"Missing monitoring features: {missing_features}")

    results = {}

    for feature in FEATURE_NAMES:
        results[feature] = monitor_feature(
            reference_df[feature],
            current_df[feature],
        )

    monitored = [
        result for result in results.values() if result["status"] != "INSUFFICIENT_DATA"
    ]

    drifted_features = [
        feature
        for feature, result in results.items()
        if result["drift_detected"] is True
    ]

    insufficient_features = [
        feature
        for feature, result in results.items()
        if result["status"] == "INSUFFICIENT_DATA"
    ]

    if insufficient_features:
        overall_status = "INSUFFICIENT_DATA"
    elif drifted_features:
        overall_status = "DRIFT_DETECTED"
    else:
        overall_status = "NO_DRIFT_DETECTED"

    return {
        "overall_status": overall_status,
        "total_features": len(FEATURE_NAMES),
        "monitored_features": len(monitored),
        "drifted_features": drifted_features,
        "insufficient_features": insufficient_features,
        "feature_results": results,
    }


def save_drift_report(report):
    """Save drift monitoring results as JSON."""

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "drift_monitoring_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report_path
