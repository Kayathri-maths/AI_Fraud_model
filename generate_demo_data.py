import pandas as pd
from uuid import uuid4
from decimal import Decimal

from dotenv import load_dotenv
from psycopg2.extras import Json
import psycopg2

# Load Neon credentials before importing the model
load_dotenv(".env.neon", override=True)

from src.prediction_api import model, FEATURE_NAMES

# Load the cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# Select 90 legitimate and 10 fraud examples
sample = pd.concat(
    [
        df[df["Class"] == 0].sample(90, random_state=42),
        df[df["Class"] == 1].sample(10, random_state=42),
    ]
)

# Prepare model input
X = sample[FEATURE_NAMES]

# Generate actual model predictions
predictions = model.predict(X)
probabilities = model.predict_proba(X)

fraud_index = list(model.classes_).index(1)

# Connect to Neon
connection = psycopg2.connect(
    host=__import__("os").getenv("DB_HOST"),
    port=__import__("os").getenv("DB_PORT"),
    dbname=__import__("os").getenv("DB_NAME"),
    user=__import__("os").getenv("DB_USER"),
    password=__import__("os").getenv("DB_PASSWORD"),
    sslmode=__import__("os").getenv("DB_SSLMODE", "require"),
)

inserted = 0

try:
    with connection.cursor() as cursor:
        for i, (_, row) in enumerate(sample.iterrows()):
            reference = f"DEMO-FINSIGHT-{uuid4()}"

            features = {name: float(row[name]) for name in FEATURE_NAMES}

            prediction = int(predictions[i])
            fraud_probability = float(probabilities[i][fraud_index])
            amount = Decimal(str(features["Amount"]))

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
                    reference,
                    amount,
                    "INR",
                    "UPI",
                    Json(features),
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

            inserted += 1

    connection.commit()
    print(f"Successfully inserted {inserted} demo transactions.")

except Exception:
    connection.rollback()
    raise

finally:
    connection.close()
