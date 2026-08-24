import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Load Confidence Scores
# -----------------------------
confidence_scores = np.load("outputs/confidence_scores.npy")

# -----------------------------
# Plot Histogram
# -----------------------------
plt.figure(figsize=(8,5))

plt.hist(
    confidence_scores,
    bins=20,
    edgecolor='black'
)

plt.title("Confidence Score Distribution")
plt.xlabel("Confidence Score")
plt.ylabel("Number of Test Images")

plt.grid(True)

# -----------------------------
# Save Figure
# -----------------------------
plt.savefig("outputs/confidence_histogram.png", dpi=300)

plt.show()

print("Histogram saved as outputs/confidence_histogram.png")