import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, f1_score, recall_score

# load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

# separate features and target
X = df.drop(columns=["Class"])
y = df["Class"]

print("Dataset Shape:", df.shape)
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

# split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# create decision tree model
model = DecisionTreeClassifier(random_state=42)

# train the model
model.fit(X_train, y_train)

print("\nDecision Tree model trained successfully!")

# generate prediction
y_pred = model.predict(X_test)

print("\nFirst 10 Predictions:")

for i in range(10):
    print(f"Actual: {y_test.iloc[i]} | Predicted: {y_pred[i]}")


# calculate the matrix
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)


print("\nDecision Tree Model Metrics")
print("---------------------------")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)
