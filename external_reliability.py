import numpy as np

# ---------------------------------------
# Load External Confidence Results
# ---------------------------------------

data = np.loadtxt(
    "dataset/external/processed/"
    "external_confidence_results.csv",
    delimiter=",",
    skiprows=1
)

# ---------------------------------------
# Extract Confidence
# ---------------------------------------

confidences = data[:, 3]

# ---------------------------------------
# Reliability Threshold
# ---------------------------------------

threshold = 0.8

print(
    "Confidence Threshold =",
    threshold
)

# ---------------------------------------
# Reliability Assessment
# ---------------------------------------

reliable = confidences >= threshold

unreliable = confidences < threshold

reliable_count = np.sum(reliable)

unreliable_count = np.sum(unreliable)

total_images = len(confidences)

# ---------------------------------------
# Percentages
# ---------------------------------------

reliable_percentage = (
    reliable_count /
    total_images
) * 100

unreliable_percentage = (
    unreliable_count /
    total_images
) * 100

# ---------------------------------------
# Average Confidence
# ---------------------------------------

average_confidence = np.mean(
    confidences
)

# ---------------------------------------
# Output
# ---------------------------------------

print("\n")
print("======================================")
print("EXTERNAL RELIABILITY ASSESSMENT")
print("======================================")

print(
    "\nTotal External Images :",
    total_images
)

print(
    "Reliable Predictions  :",
    reliable_count
)

print(
    "Unreliable Predictions:",
    unreliable_count
)

print(
    "Reliable Percentage   :",
    round(
        reliable_percentage,
        2
    ),
    "%"
)

print(
    "Unreliable Percentage :",
    round(
        unreliable_percentage,
        2
    ),
    "%"
)

print(
    "Average Confidence    :",
    round(
        average_confidence,
        4
    )
)

# ---------------------------------------
# Save Reliability Results
# ---------------------------------------

results = np.column_stack(
    (
        np.arange(
            1,
            total_images + 1
        ),

        confidences,

        reliable.astype(int)
    )
)

np.savetxt(
    "dataset/external/processed/"
    "external_reliability_results.csv",

    results,

    delimiter=",",

    header=(
        "Image,"
        "Confidence,"
        "Reliable"
    ),

    comments=""
)

print(
    "\nExternal Reliability Results "
    "Saved Successfully!"
)