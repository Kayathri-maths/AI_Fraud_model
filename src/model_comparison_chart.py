import matplotlib.pyplot as plt
import numpy as np

# Model names
models = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]

# Actual test results (percentages)
precision = [84.85, 72.04, 97.18, 37.56]
recall = [58.95, 70.53, 72.63, 84.21]
f1_score = [69.57, 71.28, 83.13, 51.95]

# Bar chart positions
x = np.arange(len(models))
width = 0.23

# Create chart
fig, ax = plt.subplots(figsize=(12, 7))

bars1 = ax.bar(x - width, precision, width, label="Precision")
bars2 = ax.bar(x, recall, width, label="Recall")
bars3 = ax.bar(x + width, f1_score, width, label="F1-score")

# Add labels
ax.set_title(
    "FinSight AI - Machine Learning Model Comparison",
    fontsize=16,
    fontweight="bold",
    pad=20,
)

ax.set_xlabel("Machine Learning Models", fontsize=12)
ax.set_ylabel("Score (%)", fontsize=12)

ax.set_xticks(x)
ax.set_xticklabels(models, rotation=10, ha="right")

ax.set_ylim(0, 110)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

# Display values above bars
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

plt.tight_layout()

# Save high-resolution image
plt.savefig("reports/model_comparison_chart.png", dpi=300, bbox_inches="tight")

print("Model comparison chart saved successfully!")
plt.show()
