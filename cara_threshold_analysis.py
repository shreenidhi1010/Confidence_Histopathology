import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt


# ============================================================
# FILE PATH
# ============================================================

FILE = (
    "dataset/external/processed/"
    "cara_external_results.csv"
)

OUTPUT_DIR = (
    "dataset/external/processed"
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(FILE)

total = len(df)


print("\n")
print("=" * 70)
print("CARA THRESHOLD SENSITIVITY ANALYSIS")
print("=" * 70)

print(
    f"Total External Images: {total}"
)


# ============================================================
# THRESHOLDS TO TEST
# ============================================================

thresholds = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80
]


# ============================================================
# ANALYSIS
# ============================================================

results = []


for threshold in thresholds:

    reliable = (
        df["CARA_Reliability_Score"]
        >= threshold
    ).sum()

    unreliable = (
        df["CARA_Reliability_Score"]
        < threshold
    ).sum()

    reliable_percentage = (
        reliable / total
    ) * 100

    unreliable_percentage = (
        unreliable / total
    ) * 100


    results.append({

        "Threshold": threshold,

        "Reliable": reliable,

        "Unreliable": unreliable,

        "Reliable_Percentage":
            reliable_percentage,

        "Unreliable_Percentage":
            unreliable_percentage
    })


# ============================================================
# CREATE DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n")
print("------------------------------------------")
print("THRESHOLD RESULTS")
print("------------------------------------------")

print(
    results_df.to_string(
        index=False,
        formatters={
            "Reliable_Percentage":
                "{:.2f}".format,

            "Unreliable_Percentage":
                "{:.2f}".format
        }
    )
)


# ============================================================
# FIND BEST BALANCED THRESHOLD
# ============================================================

# Difference between reliable and unreliable percentage
results_df["Balance_Difference"] = abs(
    results_df["Reliable_Percentage"]
    -
    results_df["Unreliable_Percentage"]
)


best_index = (
    results_df["Balance_Difference"]
    .idxmin()
)

best_threshold = results_df.loc[
    best_index,
    "Threshold"
]


print("\n")
print("------------------------------------------")
print("BALANCED THRESHOLD")
print("------------------------------------------")

print(
    f"Most Balanced Threshold: "
    f"{best_threshold:.2f}"
)


# ============================================================
# SAVE CSV
# ============================================================

output_file = os.path.join(
    OUTPUT_DIR,
    "cara_threshold_analysis.csv"
)


results_df.to_csv(
    output_file,
    index=False
)


# ============================================================
# GRAPH 1
# RELIABLE vs UNRELIABLE
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    results_df["Threshold"],
    results_df["Reliable_Percentage"],
    marker="o",
    label="Reliable %"
)

plt.plot(
    results_df["Threshold"],
    results_df["Unreliable_Percentage"],
    marker="o",
    label="Unreliable %"
)

plt.xlabel(
    "CARA Threshold"
)

plt.ylabel(
    "Percentage (%)"
)

plt.title(
    "CARA Threshold Sensitivity Analysis"
)

plt.grid(
    True,
    alpha=0.3
)

plt.legend()

plt.tight_layout()


graph_file = os.path.join(
    OUTPUT_DIR,
    "cara_threshold_sensitivity.png"
)


plt.savefig(
    graph_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# GRAPH 2
# RELIABLE COUNT
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    results_df["Threshold"],
    results_df["Reliable"],
    marker="o"
)

plt.xlabel(
    "CARA Threshold"
)

plt.ylabel(
    "Number of Reliable Predictions"
)

plt.title(
    "Reliable Predictions at Different CARA Thresholds"
)

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()


graph_file_2 = os.path.join(
    OUTPUT_DIR,
    "cara_reliable_predictions_threshold.png"
)


plt.savefig(
    graph_file_2,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 70)
print("THRESHOLD ANALYSIS COMPLETE")
print("=" * 70)

print("\nResults saved to:")
print(output_file)

print("\nGraphs saved to:")
print(graph_file)
print(graph_file_2)

print("\n")