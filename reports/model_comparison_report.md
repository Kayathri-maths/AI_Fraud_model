# FinSight AI – Fraud Detection Model Comparison Report

## 1. Project Overview

FinSight AI is a machine learning-based credit card fraud detection project.

The main objective is to identify fraudulent transactions and distinguish them from legitimate transactions using machine learning classification algorithms.

This report compares three machine learning models:

1. Logistic Regression
2. Decision Tree
3. Random Forest

The models are evaluated using accuracy, precision, recall and F1 score.

## 2. Dataset Information

**Dataset:** Credit Card Fraud Detection Dataset

**Original dataset:**
- Total records: 284,807
- Total columns: 31

**Cleaned dataset:**
- Total records: 283,726
- Total columns: 31
- Legitimate transactions: 283,253
- Fraudulent transactions: 473

**Dataset features:**
- `Time`: Time elapsed between transactions.
- `V1` to `V28`: PCA-transformed numerical features.
- `Amount`: Transaction amount.
- `Class`: Target variable (0 = Legitimate, 1 = Fraud).

## 3. Model Training Setup

All three models used the same cleaned dataset and train-test split.

| Configuration | Value |
|---|---|
| Training data | 80% |
| Testing data | 20% |
| Random state | 42 |
| Stratification | Enabled |
| Training records | 226,980 |
| Testing records | 56,746 |
| Input features | 30 |

Using the same train-test split allows a fair comparison of model performance.

## 4. Model Performance Results

The three machine learning models were evaluated using the same test dataset.

### 4.1 Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 99.91% | 84.85% | 58.95% | 69.57% |
| Decision Tree | 99.90% | 72.04% | 70.53% | 71.28% |
| Random Forest | 99.95% | 97.18% | 72.63% | 83.13% |

### 4.2 Logistic Regression

- Accuracy: 99.91%
- Precision: 84.85%
- Recall: 58.95%
- F1 Score: 69.57%

Observation: Logistic Regression achieved good precision but missed more fraudulent transactions compared with the other two models.

### 4.3 Decision Tree

- Accuracy: 99.90%
- Precision: 72.04%
- Recall: 70.53%
- F1 Score: 71.28%

Observation: Decision Tree achieved better recall than Logistic Regression but had lower precision.

### 4.4 Random Forest

- Accuracy: 99.95%
- Precision: 97.18%
- Recall: 72.63%
- F1 Score: 83.13%

Observation: Random Forest achieved the highest precision, recall and F1 score among the three models.

## 5. Current Best Model

Based on the evaluation results, Random Forest is currently the best-performing model among the three tested algorithms.

It achieved:
- Highest accuracy: 99.95%
- Highest precision: 97.18%
- Highest recall: 72.63%
- Highest F1 score: 83.13%

However, further evaluation and model improvements are required before final model selection.

## 6. Model Strengths and Limitations

### 6.1 Logistic Regression

**Strengths:**
- Simple and easy to understand.
- Fast to train.
- Provides probability estimates.
- Useful as a baseline classification model.

**Limitations:**
- Recall is relatively low at 58.95%.
- Misses more fraudulent transactions than the other tested models.

### 6.2 Decision Tree

**Strengths:**
- Easy to understand and interpret.
- Can learn nonlinear decision rules.
- Achieved better recall than Logistic Regression.

**Limitations:**
- Lower precision of 72.04%.
- Can overfit training data.

### 6.3 Random Forest

**Strengths:**
- Combines multiple decision trees.
- Achieved the highest precision of 97.18%.
- Achieved the highest recall of 72.63%.
- Achieved the highest F1 score of 83.13%.

**Limitations:**
- More computationally expensive than a single decision tree.
- More difficult to interpret than an individual decision tree.
- Still misses 26 actual fraudulent transactions.

## 7. Recommendations

Based on the current experimental results:

1. Continue with Random Forest as the leading candidate.
2. Investigate false negatives to understand missed fraud transactions.
3. Experiment with different classification thresholds.
4. Evaluate class imbalance handling techniques.
5. Use precision, recall and F1 score instead of relying only on accuracy.
6. Perform further validation before finalizing the production model.

## 8. Final Conclusion

Three machine learning classification models were trained and evaluated for credit card fraud detection.

Random Forest achieved the strongest overall results among the three tested models, with an F1 score of 83.13%.

However, the model still missed 26 fraudulent transactions in the test dataset. Further improvements and validation are required before production deployment.

This comparison provides a foundation for selecting and improving the fraud detection model in the upcoming project tasks.

