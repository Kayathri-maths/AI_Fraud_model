import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

# Random Forest confusion matrix
cm = np.array([[56649, 2], [26, 69]])

# Create visualization
fig, ax = plt.subplots(figsize=(8, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=["Legitimate", "Fraud"]
)

display.plot(ax=ax, cmap="Blues", values_format=",d", colorbar=False)

ax.set_title(
    "FinSight AI - Random Forest Confusion Matrix",
    fontsize=15,
    fontweight="bold",
    pad=18,
)

ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("Actual Label", fontsize=12)

plt.tight_layout()

# Save image
plt.savefig("reports/random_forest_confusion_matrix.png", dpi=300, bbox_inches="tight")

print("Confusion matrix chart saved successfully!")

plt.show()
