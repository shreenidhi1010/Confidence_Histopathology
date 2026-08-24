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
    "dataset/processed/cara/risk_coverage_curve.csv"
)

OUTPUT_FIGURE = (
    "dataset/processed/cara/risk_coverage_curve.png"
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print()
print("=" * 70)
print("CARA RISK-COVERAGE ANALYSIS")
print("=" * 70)

print(
    "Total Images:",
    len(df)
)


# ============================================================
# REQUIRED COLUMNS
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
            f"Missing required column: {column}"
        )


# ============================================================
# CORRECTNESS
# ============================================================

df["Correct"] = (
    df["Actual_Label"]
    ==
    df["Predicted_Label"]
)


# ============================================================
# SCORES
# ============================================================

softmax_scores = (
    df["Prediction_Confidence"].values
)

cara_scores = (
    df["CARA_Reliability_Score"].values
)

correct = (
    df["Correct"].values
)


# ============================================================
# FUNCTION TO CALCULATE RISK-COVERAGE
# ============================================================

def calculate_risk_coverage(
    scores,
    correct,
    coverage_values
):

    total = len(scores)

    results = []

    # Highest score = most reliable
    sorted_indices = np.argsort(
        scores
    )[::-1]

    for coverage in coverage_values:

        n = int(
            np.floor(
                coverage * total
            )
        )

        n = max(
            1,
            min(
                n,
                total
            )
        )

        selected_indices = (
            sorted_indices[:n]
        )

        selected_correct = (
            correct[selected_indices]
        )

        accuracy = np.mean(
            selected_correct
        )

        risk = (
            1.0 - accuracy
        )

        actual_coverage = (
            n / total
        )

        results.append({
            "Coverage": actual_coverage * 100,
            "Risk": risk * 100,
            "Accuracy": accuracy * 100,
            "Selected": n
        })

    return pd.DataFrame(
        results
    )


# ============================================================
# COVERAGE RANGE
# ============================================================

coverage_values = np.linspace(
    0.10,
    1.00,
    19
)


# ============================================================
# SOFTMAX
# ============================================================

softmax_results = (
    calculate_risk_coverage(
        softmax_scores,
        correct,
        coverage_values
    )
)


softmax_results = (
    softmax_results.rename(
        columns={
            "Coverage":
                "Softmax_Coverage",

            "Risk":
                "Softmax_Risk",

            "Accuracy":
                "Softmax_Accuracy",

            "Selected":
                "Softmax_Selected"
        }
    )
)


# ============================================================
# CARA
# ============================================================

cara_results = (
    calculate_risk_coverage(
        cara_scores,
        correct,
        coverage_values
    )
)


cara_results = (
    cara_results.rename(
        columns={
            "Coverage":
                "CARA_Coverage",

            "Risk":
                "CARA_Risk",

            "Accuracy":
                "CARA_Accuracy",

            "Selected":
                "CARA_Selected"
        }
    )
)


# ============================================================
# COMBINE RESULTS
# ============================================================

results = pd.DataFrame({

    "Coverage":
        softmax_results[
            "Softmax_Coverage"
        ],

    "Softmax_Risk":
        softmax_results[
            "Softmax_Risk"
        ],

    "CARA_Risk":
        cara_results[
            "CARA_Risk"
        ],

    "Softmax_Accuracy":
        softmax_results[
            "Softmax_Accuracy"
        ],

    "CARA_Accuracy":
        cara_results[
            "CARA_Accuracy"
        ],

    "Softmax_Selected":
        softmax_results[
            "Softmax_Selected"
        ],

    "CARA_Selected":
        cara_results[
            "CARA_Selected"
        ]
})


# ============================================================
# RISK REDUCTION
# ============================================================

results[
    "Risk_Reduction"
] = (
    results["Softmax_Risk"]
    -
    results["CARA_Risk"]
)


results[
    "Accuracy_Improvement"
] = (
    results["CARA_Accuracy"]
    -
    results["Softmax_Accuracy"]
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("-" * 70)
print("RISK-COVERAGE RESULTS")
print("-" * 70)

print(
    f"{'Coverage':<12}"
    f"{'Softmax Risk':<16}"
    f"{'CARA Risk':<16}"
    f"{'Risk Reduction':<16}"
)

for _, row in results.iterrows():

    print(
        f"{row['Coverage']:<12.1f}"
        f"{row['Softmax_Risk']:<16.2f}"
        f"{row['CARA_Risk']:<16.2f}"
        f"{row['Risk_Reduction']:<16.2f}"
    )


# ============================================================
# FIND BEST IMPROVEMENT
# ============================================================

best_index = (
    results[
        "Risk_Reduction"
    ].idxmax()
)

best_row = (
    results.loc[best_index]
)


print()
print("-" * 70)
print("BEST CARA IMPROVEMENT")
print("-" * 70)

print(
    "Coverage:",
    f"{best_row['Coverage']:.1f}%"
)

print(
    "Softmax Risk:",
    f"{best_row['Softmax_Risk']:.2f}%"
)

print(
    "CARA Risk:",
    f"{best_row['CARA_Risk']:.2f}%"
)

print(
    "Risk Reduction:",
    f"{best_row['Risk_Reduction']:.2f} percentage points"
)


# ============================================================
# SAVE CSV
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

results.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# RISK-COVERAGE CURVE
# ============================================================

plt.figure(
    figsize=(9, 6)
)

plt.plot(
    results["Softmax_Risk"],
    results["Coverage"],
    marker="o",
    linewidth=2,
    label="Conventional Softmax"
)

plt.plot(
    results["CARA_Risk"],
    results["Coverage"],
    marker="o",
    linewidth=2,
    label="Proposed CARA"
)

plt.xlabel(
    "Risk (%)"
)

plt.ylabel(
    "Coverage (%)"
)

plt.title(
    "Risk-Coverage Curve: Softmax vs CARA"
)

plt.grid(
    True,
    alpha=0.3
)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_FIGURE,
    dpi=300
)

plt.close()


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("RISK-COVERAGE ANALYSIS COMPLETE")
print("=" * 70)

print()
print("CSV saved:")
print(OUTPUT_CSV)

print()
print("Figure saved:")
print(OUTPUT_FIGURE)