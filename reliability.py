import numpy as np

# ------------------------------------
# Load Confidence Scores
# ------------------------------------

confidence_scores = np.load("outputs/confidence_scores.npy")

# ------------------------------------
# Threshold
# ------------------------------------

threshold = 0.80

print("Confidence Threshold =", threshold)

print("\nReliability Assessment\n")

reliable = 0
unreliable = 0

results = []

for i, score in enumerate(confidence_scores):

    if score >= threshold:

        label = "Reliable"
        reliable += 1

    else:

        label = "Unreliable"
        unreliable += 1

    results.append(label)

    if i < 10:

        print("----------------------------------")
        print("Image :", i+1)
        print("Confidence :", round(score,4))
        print("Prediction :", label)

# ------------------------------------
# Statistics
# ------------------------------------

print("\n----------------------------------")

print("Total Test Images :", len(confidence_scores))

print("Reliable Predictions :", reliable)

print("Unreliable Predictions :", unreliable)

print("Reliable Percentage :", round(reliable/len(confidence_scores)*100,2),"%")

print("Unreliable Percentage :", round(unreliable/len(confidence_scores)*100,2),"%")

np.save("outputs/reliability_labels.npy", results)

print("\nReliability Labels Saved Successfully!")