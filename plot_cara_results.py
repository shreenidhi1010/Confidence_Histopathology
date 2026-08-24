import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os


# ============================================================
# CARA RESULTS VISUALIZATION
# ============================================================

INPUT_FILE = (
    "dataset/external/processed/"
    "cara_external_results.csv"
)

OUTPUT_DIR = (
    "dataset/external/processed/"
    "cara_figures"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

data = pd.read_csv(
    INPUT_FILE
)

print("\n==========================================")
print("CARA VISUALIZATION")
print("==========================================")

print(
    "Total Images:",
    len(data)
)


# ============================================================
# 1. SOFTMAX vs CARA AVERAGE SCORE
# ============================================================

softmax_mean = (
    data["Confidence"].mean()
)

cara_mean = (
    data["CARA_Reliability_Score"].mean()
)


methods = [
    "Softmax",
    "CARA"
]

scores = [
    softmax_mean,
    cara_mean
]


plt.figure(
    figsize=(8, 6)
)

plt.bar(
    methods,
    scores
)

plt.ylabel(
    "Average Score"
)

plt.title(
    "Average Reliability Score: Softmax vs CARA"
)

plt.ylim(
    0,
    1
)

for i, value in enumerate(scores):

    plt.text(
        i,
        value + 0.02,
        f"{value:.4f}",
        ha="center"
    )


plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "01_softmax_vs_cara_average_score.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 2. RELIABLE vs UNRELIABLE
# ============================================================

softmax_reliable = (
    data["Softmax_Status"]
    == "Reliable"
).sum()

softmax_unreliable = (
    data["Softmax_Status"]
    == "Unreliable"
).sum()

cara_reliable = (
    data["CARA_Status"]
    == "Reliable"
).sum()

cara_unreliable = (
    data["CARA_Status"]
    == "Unreliable"
).sum()


softmax_reliable_pct = (
    softmax_reliable /
    len(data)
) * 100

softmax_unreliable_pct = (
    softmax_unreliable /
    len(data)
) * 100

cara_reliable_pct = (
    cara_reliable /
    len(data)
) * 100

cara_unreliable_pct = (
    cara_unreliable /
    len(data)
) * 100


methods = [
    "Softmax",
    "CARA"
]


reliable = [
    softmax_reliable_pct,
    cara_reliable_pct
]


unreliable = [
    softmax_unreliable_pct,
    cara_unreliable_pct
]


x = np.arange(
    len(methods)
)

width = 0.35


plt.figure(
    figsize=(9, 6)
)

plt.bar(
    x - width / 2,
    reliable,
    width,
    label="Reliable"
)

plt.bar(
    x + width / 2,
    unreliable,
    width,
    label="Unreliable"
)

plt.xticks(
    x,
    methods
)

plt.ylabel(
    "Percentage (%)"
)

plt.title(
    "Reliable and Unreliable Predictions: Softmax vs CARA"
)

plt.ylim(
    0,
    100
)

plt.legend()


for i, value in enumerate(reliable):

    plt.text(
        i - width / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )


for i, value in enumerate(unreliable):

    plt.text(
        i + width / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )


plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "02_reliable_unreliable_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 3. CARA SCORE DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(9, 6)
)

plt.hist(
    data["CARA_Reliability_Score"],
    bins=20
)

plt.xlabel(
    "CARA Reliability Score"
)

plt.ylabel(
    "Number of Images"
)

plt.title(
    "Distribution of CARA Reliability Scores"
)

plt.xlim(
    0,
    1
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "03_cara_score_distribution.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 4. SOFTMAX vs CARA SCORE DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(9, 6)
)

plt.hist(
    data["Confidence"],
    bins=20,
    alpha=0.6,
    label="Softmax"
)

plt.hist(
    data["CARA_Reliability_Score"],
    bins=20,
    alpha=0.6,
    label="CARA"
)

plt.xlabel(
    "Score"
)

plt.ylabel(
    "Number of Images"
)

plt.title(
    "Softmax Confidence vs CARA Reliability Score"
)

plt.xlim(
    0,
    1
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "04_softmax_vs_cara_distribution.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n------------------------------------------")
print("FIGURES GENERATED")
print("------------------------------------------")

print(
    "1. Average Score Comparison"
)

print(
    "2. Reliable vs Unreliable Comparison"
)

print(
    "3. CARA Score Distribution"
)

print(
    "4. Softmax vs CARA Distribution"
)


print("\nFigures saved in:")

print(
    OUTPUT_DIR
)

print("\n==========================================")
print("VISUALIZATION COMPLETE")
print("==========================================")