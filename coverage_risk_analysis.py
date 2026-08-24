import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = (
    "dataset/processed/cara/cara_pannuke_results.csv"
)

OUTPUT_DIR = (
    "dataset/processed/cara"
)

OUTPUT_CSV = (
    "dataset/processed/cara/coverage_risk_analysis.csv"
)


# ============================================================
# LOAD RESULTS
# ============================================================

df = pd.read_csv(INPUT_FILE)

print()
print("=" * 70)
print("COVERAGE - RISK ANALYSIS")
print("=" * 70)

print(
    "Total Images:",
    len(df)
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Actual_Label",
    "Predicted_Label",
    "Prediction_Confidence",
    "CARA_Reliability_Score"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column not found: {column}"
        )


# ============================================================
# CORRECT / INCORRECT PREDICTION
# ============================================================

df["Correct"] = (
    df["Actual_Label"]
    ==
    df["Predicted_Label"]
)


# ============================================================
# GET SCORES
# ============================================================

softmax_scores = (
    df["Prediction_Confidence"]
    .values
)

cara_scores = (
    df["CARA_Reliability_Score"]
    .values
)

correct = (
    df["Correct"]
    .values
)


# ============================================================
# COVERAGE LEVELS
# ============================================================

coverage_levels = [
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    1.00
]


# ============================================================
# CALCULATE PERFORMANCE AT FIXED COVERAGE
# ============================================================

def calculate_at_coverage(
    scores,
    correct,
    coverage
):

    total = len(scores)

    number_selected = int(
        np.floor(
            total * coverage
        )
    )

    number_selected = max(
        1,
        number_selected
    )

    # Sort predictions from highest
    # confidence/reliability to lowest

    indices = np.argsort(
        scores
    )[::-1]

    selected = indices[
        :number_selected
    ]

    selected_correct = (
        correct[selected]
    )

    accuracy = np.mean(
        selected_correct
    )

    risk = (
        1.0 - accuracy
    )

    actual_coverage = (
        len(selected)
        /
        total
    )

    return (
        actual_coverage,
        accuracy,
        risk,
        len(selected)
    )


# ============================================================
# ANALYSIS
# ============================================================

results = []


print()
print("-" * 70)
print("COVERAGE COMPARISON")
print("-" * 70)

print(
    f"{'Coverage':<12}"
    f"{'Softmax Acc':<15}"
    f"{'CARA Acc':<15}"
    f"{'Softmax Risk':<15}"
    f"{'CARA Risk':<15}"
)


for coverage in coverage_levels:

    (
        softmax_cov,
        softmax_acc,
        softmax_risk,
        softmax_n
    ) = calculate_at_coverage(
        softmax_scores,
        correct,
        coverage
    )

    (
        cara_cov,
        cara_acc,
        cara_risk,
        cara_n
    ) = calculate_at_coverage(
        cara_scores,
        correct,
        coverage
    )


    print(
        f"{coverage * 100:<12.0f}"
        f"{softmax_acc * 100:<15.2f}"
        f"{cara_acc * 100:<15.2f}"
        f"{softmax_risk * 100:<15.2f}"
        f"{cara_risk * 100:<15.2f}"
    )


    results.append({

        "Target_Coverage":
            coverage * 100,

        "Softmax_Coverage":
            softmax_cov * 100,

        "Softmax_Accuracy":
            softmax_acc * 100,

        "Softmax_Risk":
            softmax_risk * 100,

        "CARA_Coverage":
            cara_cov * 100,

        "CARA_Accuracy":
            cara_acc * 100,

        "CARA_Risk":
            cara_risk * 100,

        "Softmax_Selected":
            softmax_n,

        "CARA_Selected":
            cara_n
    })


# ============================================================
# CREATE DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# CARA IMPROVEMENT
# ============================================================

results_df[
    "CARA_Accuracy_Improvement"
] = (
    results_df["CARA_Accuracy"]
    -
    results_df["Softmax_Accuracy"]
)


results_df[
    "CARA_Risk_Reduction"
] = (
    results_df["Softmax_Risk"]
    -
    results_df["CARA_Risk"]
)


# ============================================================
# SAVE RESULTS
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# PRINT IMPROVEMENT
# ============================================================

print()
print("-" * 70)
print("CARA IMPROVEMENT AT EACH COVERAGE")
print("-" * 70)


for _, row in results_df.iterrows():

    print(
        f"Coverage "
        f"{row['Target_Coverage']:.0f}% | "
        f"Accuracy improvement: "
        f"{row['CARA_Accuracy_Improvement']:.2f} "
        f"percentage points | "
        f"Risk reduction: "
        f"{row['CARA_Risk_Reduction']:.2f} "
        f"percentage points"
    )


# ============================================================
# FIGURE 1
# COVERAGE VS ACCURACY
# ============================================================

plt.figure(
    figsize=(9, 6)
)

plt.plot(
    results_df["Softmax_Coverage"],
    results_df["Softmax_Accuracy"],
    marker="o",
    linewidth=2,
    label="Conventional Softmax"
)

plt.plot(
    results_df["CARA_Coverage"],
    results_df["CARA_Accuracy"],
    marker="o",
    linewidth=2,
    label="Proposed CARA"
)

plt.xlabel(
    "Coverage (%)"
)

plt.ylabel(
    "Selective Accuracy (%)"
)

plt.title(
    "Coverage vs Selective Accuracy"
)

plt.grid(
    True,
    alpha=0.3
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "coverage_vs_accuracy.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 2
# COVERAGE VS RISK
# ============================================================

plt.figure(
    figsize=(9, 6)
)

plt.plot(
    results_df["Softmax_Coverage"],
    results_df["Softmax_Risk"],
    marker="o",
    linewidth=2,
    label="Conventional Softmax"
)

plt.plot(
    results_df["CARA_Coverage"],
    results_df["CARA_Risk"],
    marker="o",
    linewidth=2,
    label="Proposed CARA"
)

plt.xlabel(
    "Coverage (%)"
)

plt.ylabel(
    "Prediction Risk / Error (%)"
)

plt.title(
    "Coverage vs Prediction Risk"
)

plt.grid(
    True,
    alpha=0.3
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "coverage_vs_risk.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("COVERAGE - RISK ANALYSIS COMPLETE")
print("=" * 70)

print()
print("CSV saved:")
print(OUTPUT_CSV)

print()
print("Figures saved:")

print(
    os.path.join(
        OUTPUT_DIR,
        "coverage_vs_accuracy.png"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "coverage_vs_risk.png"
    )
)