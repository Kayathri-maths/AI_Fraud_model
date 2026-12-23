from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Load the saved model
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "random_forest_pipeline.joblib"

model = joblib.load(MODEL_PATH)

# Expected model input features in training order
FEATURE_NAMES = list(model.feature_names_in_)

app = FastAPI(
    title="FinSight AI Fraud Detection API",
    description="Predict whether a credit card transaction is fraudulent.",
    version="1.0.0",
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


@app.post("/predict")
def predict_transaction(request: PredictionRequest):
    try:
        received_features = request.features

        missing_features = [
            name for name in FEATURE_NAMES if name not in received_features
        ]

        extra_features = [
            name for name in received_features if name not in FEATURE_NAMES
        ]

        if missing_features or extra_features:
            raise HTTPException(
                status_code=400,
                detail={
                    "missing_features": missing_features,
                    "extra_features": extra_features,
                },
            )

        # Preserve the exact feature order used during training
        input_data = pd.DataFrame(
            [[received_features[name] for name in FEATURE_NAMES]],
            columns=FEATURE_NAMES,
        )

        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]

        fraud_index = list(model.classes_).index(1)
        fraud_probability = float(probabilities[fraud_index])

        return {
            "prediction": prediction,
            "status": "Fraud" if prediction == 1 else "Legitimate",
            "fraud_probability": round(fraud_probability, 6),
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )
