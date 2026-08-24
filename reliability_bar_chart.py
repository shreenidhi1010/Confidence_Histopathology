import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Load Reliability Labels
# -----------------------------
labels = np.load("outputs/reliability_labels.npy", allow_pickle=True)

# -----------------------------
# Count Reliable/Unreliable
# -----------------------------
reliable = np.sum(labels == "Reliable")
unreliable = np.sum(labels == "Unreliable")

print("Reliable :", reliable)
print("Unreliable :", unreliable)

# -----------------------------
# Plot Bar Chart
# -----------------------------
categories = ["Reliable", "Unreliable"]
counts = [reliable, unreliable]

plt.figure(figsize=(6,5))

bars = plt.bar(categories, counts)

plt.title("Reliability Assessment")
plt.xlabel("Prediction Category")
plt.ylabel("Number of Images")

# Display values on bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 5,
        str(int(height)),
        ha='center'
    )

plt.grid(axis='y')

# -----------------------------
# Save Figure
# -----------------------------
plt.savefig("outputs/reliability_bar_chart.png", dpi=300)

plt.show()

print("\nBar Chart Saved Successfully!")