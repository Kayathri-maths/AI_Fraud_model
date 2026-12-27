import pandas as pd

from src.drift_monitoring import (
    reference_df,
    monitor_data_drift,
    monitor_feature,
)


def test_no_drift_detected():
    # Arrange
    current = reference_df.sample(n=1000, random_state=42).copy()

    # Act
    report = monitor_data_drift(current)

    # Assert
    assert report["overall_status"] == "NO_DRIFT_DETECTED"
    assert report["drifted_features"] == []


def test_drift_detected():
    # Arrange
    current = reference_df.sample(n=1000, random_state=42).copy()

    current["Amount"] = current["Amount"] * 3 + 50

    # Act
    report = monitor_data_drift(current)

    # Assert
    assert report["overall_status"] == "DRIFT_DETECTED"
    assert "Amount" in report["drifted_features"]


def test_insufficient_data():
    # Arrange
    current = reference_df.sample(n=3, random_state=42).copy()

    # Act
    report = monitor_data_drift(current)

    # Assert
    assert report["overall_status"] == "INSUFFICIENT_DATA"
    assert len(report["insufficient_features"]) == 30


def test_missing_feature():
    # Arrange
    current = reference_df.sample(n=1000, random_state=42).copy()

    current = current.drop(columns=["Amount"])

    # Act and Assert
    try:
        monitor_data_drift(current)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "Amount" in str(error)
