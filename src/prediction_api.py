from pathlib import Path
from uuid import uuid4
from decimal import Decimal
from psycopg2.extras import Json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from src.shap_explanations import analyze_transaction, FEATURE_NAMES
from src.database import get_db_connection
from src.drift_monitoring import monitor_data_drift, save_drift_report

# Load the saved Random Forest model
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "random_forest_pipeline.joblib"

model = joblib.load(MODEL_PATH)
FEATURE_NAMES = list(model.feature_names_in_)

app = FastAPI(
    title="FinSight AI Fraud Detection API",
    description="Predict and store credit card transaction fraud results.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://finsight-ai-fraud-dashboard-2or8ebkmo-kayathri-maths-projects.vercel.app",
        "https://finsight-ai-fraud-dashboard-git-main-kayathri-maths-projects.vercel.app/",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    features: dict[str, float] = Field(
        ...,
        description="Transaction data containing all 30 model features.",
    )


@app.get("/")
def home():
    return {
        "message": "FinSight AI Fraud Detection API is running",
        "model": "Random Forest",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/dashboard/summary")
def dashboard_summary():
    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    COUNT(*) AS total_transactions,
                    COUNT(*) FILTER (
                        WHERE fp.prediction = 0
                    ) AS legitimate_transactions,
                    COUNT(*) FILTER (
                        WHERE fp.prediction = 1
                    ) AS fraud_transactions,
                    COALESCE(
                        ROUND(
                            100.0 * COUNT(*) FILTER (
                                WHERE fp.prediction = 1
                            ) / NULLIF(COUNT(*), 0),
                            2
                        ),
                        0
                    ) AS fraud_rate
                FROM transactions t
                JOIN fraud_predictions fp
                    ON t.id = fp.transaction_id;
                """
            )

            result = cursor.fetchone()

        return {
            "total_transactions": result[0],
            "legitimate_transactions": result[1],
            "fraud_transactions": result[2],
            "fraud_rate": float(result[3]),
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Dashboard summary failed: {str(error)}",
        )

    finally:
        connection.close()


@app.get("/dashboard/transactions")
def dashboard_transactions():
    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    t.id,
                    t.transaction_reference,
                    t.amount,
                    t.currency,
                    t.payment_method,
                    fp.prediction,
                    fp.fraud_probability,
                    fp.model_name,
                    fp.predicted_at
                FROM transactions t
                JOIN fraud_predictions fp
                    ON t.id = fp.transaction_id
                ORDER BY fp.predicted_at DESC;
                """
            )

            rows = cursor.fetchall()

        return [
            {
                "transaction_id": row[0],
                "transaction_reference": row[1],
                "amount": float(row[2]),
                "currency": row[3],
                "payment_method": row[4],
                "prediction": row[5],
                "status": "Fraud" if row[5] == 1 else "Legitimate",
                "fraud_probability": float(row[6]),
                "model_name": row[7],
                "predicted_at": row[8].isoformat(),
            }
            for row in rows
        ]

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Transaction history failed: {str(error)}",
        )

    finally:
        connection.close()


@app.get("/dashboard/transactions/{transaction_id}/explanation")
def transaction_explanation(transaction_id: int):
    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT model_features
                FROM transactions
                WHERE id = %s;
                """,
                (transaction_id,),
            )

            row = cursor.fetchone()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Transaction not found.",
            )

        features = row[0]

        if not features:
            raise HTTPException(
                status_code=400,
                detail="Transaction features are unavailable.",
            )

        missing_features = [name for name in FEATURE_NAMES if name not in features]

        if missing_features:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Transaction has incomplete model features.",
                    "missing_features": missing_features,
                },
            )

        transaction = pd.DataFrame(
            [[features[name] for name in FEATURE_NAMES]],
            columns=FEATURE_NAMES,
        )

        explanation = analyze_transaction(
            transaction,
            transaction_id=str(transaction_id),
        )

        return explanation

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Transaction explanation failed: {str(error)}",
        )

    finally:
        connection.close()


@app.post("/predict")
def predict_transaction(request: PredictionRequest):
    received_features = request.features

    missing_features = [name for name in FEATURE_NAMES if name not in received_features]
    extra_features = [name for name in received_features if name not in FEATURE_NAMES]

    if missing_features or extra_features:
        raise HTTPException(
            status_code=400,
            detail={
                "missing_features": missing_features,
                "extra_features": extra_features,
            },
        )

    try:
        # Preserve the exact feature order used during training
        input_data = pd.DataFrame(
            [[received_features[name] for name in FEATURE_NAMES]],
            columns=FEATURE_NAMES,
        )

        # Generate prediction
        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]

        fraud_index = list(model.classes_).index(1)
        fraud_probability = float(probabilities[fraud_index])

        # Generate a unique transaction reference
        transaction_reference = str(uuid4())

        # Extract amount from model features
        amount = Decimal(str(received_features["Amount"]))

        if amount < 0:
            raise HTTPException(
                status_code=400,
                detail="Transaction amount cannot be negative.",
            )

        # Store transaction and prediction in one database transaction
        connection = get_db_connection()

        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO transactions (
                        transaction_reference,
                        amount,
                        currency,
                        payment_method,
                        model_features
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        transaction_reference,
                        amount,
                        "INR",
                        "UNKNOWN",
                        Json(received_features),
                    ),
                )

                transaction_id = cursor.fetchone()[0]

                cursor.execute(
                    """
                    INSERT INTO fraud_predictions (
                        transaction_id,
                        prediction,
                        fraud_probability,
                        model_name
                    )
                    VALUES (%s, %s, %s, %s);
                    """,
                    (
                        transaction_id,
                        prediction,
                        fraud_probability,
                        "Random Forest",
                    ),
                )

            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

        return {
            "transaction_reference": transaction_reference,
            "transaction_id": transaction_id,
            "prediction": prediction,
            "status": "Fraud" if prediction == 1 else "Legitimate",
            "fraud_probability": round(fraud_probability, 6),
            "database_status": "Saved successfully",
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction or database operation failed: {str(error)}",
        )


@app.get("/dashboard/drift")
def get_drift_monitoring():
    """Monitor input feature drift using stored transactions."""

    connection = None

    try:
        connection = get_db_connection()

        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT model_features
                FROM transactions
                WHERE model_features IS NOT NULL
                ORDER BY created_at DESC;
            """)

            rows = cursor.fetchall()

        current_data = [row[0] for row in rows if isinstance(row[0], dict)]

        current_df = pd.DataFrame(current_data, columns=FEATURE_NAMES)

        report = monitor_data_drift(current_df)

        report["current_samples"] = len(current_df)

        report_path = save_drift_report(report)

        return {
            **report,
            "report_saved": True,
            "report_file": str(report_path.name),
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Drift monitoring failed: {str(error)}",
        )

    finally:
        if connection is not None:
            connection.close()
