
-- Transactions table
CREATE TABLE IF NOT EXISTS transactions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    transaction_reference VARCHAR(100) UNIQUE,
    amount NUMERIC(15, 2) NOT NULL CHECK (amount >= 0),
    currency VARCHAR(10) DEFAULT 'INR',
    payment_method VARCHAR(50),
    model_features JSONB NOT NULL,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Fraud predictions table
CREATE TABLE IF NOT EXISTS fraud_predictions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    transaction_id BIGINT NOT NULL
        REFERENCES transactions(id) ON DELETE CASCADE,
    prediction INTEGER NOT NULL CHECK (prediction IN (0, 1)),
    fraud_probability NUMERIC(8, 6) NOT NULL
        CHECK (fraud_probability BETWEEN 0 AND 1),
    model_name VARCHAR(100) NOT NULL,
    predicted_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Indexes
CREATE INDEX idx_transactions_created_at
    ON transactions(created_at);

CREATE INDEX idx_fraud_predictions_transaction_id
    ON fraud_predictions(transaction_id);

CREATE INDEX idx_fraud_predictions_prediction
    ON fraud_predictions(prediction);
