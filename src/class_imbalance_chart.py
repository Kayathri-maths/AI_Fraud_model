import matplotlib.pyplot as plt

# Dataset distribution
labels = ["Legitimate Transactions", "Fraudulent Transactions"]
counts = [283253, 473]

# Calculate percentages
total = sum(counts)
percentages = [(count / total) * 100 for count in counts]

# Create chart
fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(labels, counts)

ax.set_title(
    "FinSight AI - Credit Card Fraud Dataset Distribution",
    fontsize=15,
    fontweight="bold",
    pad=18,
)

ax.set_ylabel("Number of Transactions", fontsize=12)
ax.set_xlabel("Transaction Class", fontsize=12)

# Add count and percentage labels
for bar, count, percentage in zip(bars, counts, percentages):
    ax.annotate(
        f"{count:,}\n({percentage:.2f}%)",
        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=10,
    )

ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save chart
plt.savefig("reports/class_imbalance_chart.png", dpi=300, bbox_inches="tight")

print("Class imbalance chart saved successfully!")

plt.show()
