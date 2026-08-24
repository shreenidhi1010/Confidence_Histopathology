import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RESULT_FILE = (
    "dataset/processed/cara/cara_pannuke_results.csv"
)

OUTPUT_FILE = (
    "dataset/processed/cara/cara_pannuke_evaluation.csv"
)


# ============================================================
# LOAD RESULTS
# ============================================================

df = pd.read_csv(
    RESULT_FILE
)

print()
print("=" * 70)
print("PANNUKE CARA EFFECTIVENESS EVALUATION")
print("=" * 70)

print(
    "Total Images:",
    len(df)
)


# ============================================================
# TRUE / FALSE PREDICTION
# ============================================================

df["Correct"] = (
    df["Actual_Label"]
    ==
    df["Predicted_Label"]
)


# ============================================================
# SOFTMAX
# ============================================================

softmax_reliable = (
    df["Softmax_Status"]
    ==
    "Reliable"
)

softmax_count = int(
    softmax_reliable.sum()
)

softmax_coverage = (
    softmax_count
    /
    len(df)
    *
    100
)

softmax_accuracy = (
    df.loc[
        softmax_reliable,
        "Correct"
    ].mean()
)

softmax_error = (
    1 -
    softmax_accuracy
)


# ============================================================
# CARA
# ============================================================

cara_reliable = (
    df["CARA_Status"]
    ==
    "Reliable"
)

cara_count = int(
    cara_reliable.sum()
)

cara_coverage = (
    cara_count
    /
    len(df)
    *
    100
)

cara_accuracy = (
    df.loc[
        cara_reliable,
        "Correct"
    ].mean()
)

cara_error = (
    1 -
    cara_accuracy
)


# ============================================================
# OVERALL ACCURACY
# ============================================================

overall_accuracy = (
    df["Correct"].mean()
)


# ============================================================
# PRINT MAIN RESULTS
# ============================================================

print()
print("-" * 70)
print("OVERALL MODEL PERFORMANCE")
print("-" * 70)

print(
    f"Overall Test Accuracy: "
    f"{overall_accuracy:.4f}"
)


print()
print("-" * 70)
print("CONVENTIONAL SOFTMAX")
print("-" * 70)

print(
    f"Reliable Predictions: "
    f"{softmax_count}"
)

print(
    f"Coverage: "
    f"{softmax_coverage:.2f}%"
)

print(
    f"Reliable Prediction Accuracy: "
    f"{softmax_accuracy:.4f}"
)

print(
    f"Reliable Prediction Error: "
    f"{softmax_error:.4f}"
)


print()
print("-" * 70)
print("PROPOSED CARA")
print("-" * 70)

print(
    f"Reliable Predictions: "
    f"{cara_count}"
)

print(
    f"Coverage: "
    f"{cara_coverage:.2f}%"
)

print(
    f"Reliable Prediction Accuracy: "
    f"{cara_accuracy:.4f}"
)

print(
    f"Reliable Prediction Error: "
    f"{cara_error:.4f}"
)


# ============================================================
# IMPROVEMENT
# ============================================================

accuracy_change = (
    cara_accuracy
    -
    softmax_accuracy
)

coverage_change = (
    cara_coverage
    -
    softmax_coverage
)

error_change = (
    cara_error
    -
    softmax_error
)


print()
print("-" * 70)
print("CARA EFFECTIVENESS")
print("-" * 70)

print(
    f"Change in Reliable Accuracy: "
    f"{accuracy_change:.4f}"
)

print(
    f"Change in Coverage: "
    f"{coverage_change:.2f} percentage points"
)

print(
    f"Change in Reliable Error: "
    f"{error_change:.4f}"
)


# ============================================================
# RELIABILITY DECISION MATRIX
# ============================================================

softmax_reliable_cara_reliable = (
    softmax_reliable
    &
    cara_reliable
)

softmax_reliable_cara_unreliable = (
    softmax_reliable
    &
    ~cara_reliable
)

softmax_unreliable_cara_reliable = (
    ~softmax_reliable
    &
    cara_reliable
)

softmax_unreliable_cara_unreliable = (
    ~softmax_reliable
    &
    ~cara_reliable
)


print()
print("-" * 70)
print("SOFTMAX vs CARA DECISION MATRIX")
print("-" * 70)

print(
    "Softmax Reliable + CARA Reliable:",
    int(
        softmax_reliable_cara_reliable.sum()
    )
)

print(
    "Softmax Reliable + CARA Unreliable:",
    int(
        softmax_reliable_cara_unreliable.sum()
    )
)

print(
    "Softmax Unreliable + CARA Reliable:",
    int(
        softmax_unreliable_cara_reliable.sum()
    )
)

print(
    "Softmax Unreliable + CARA Unreliable:",
    int(
        softmax_unreliable_cara_unreliable.sum()
    )
)


# ============================================================
# AGREEMENT
# ============================================================

agreement = (
    df["Softmax_Status"]
    ==
    df["CARA_Status"]
)

agreement_count = int(
    agreement.sum()
)

disagreement_count = (
    len(df)
    -
    agreement_count
)

agreement_percentage = (
    agreement_count
    /
    len(df)
    *
    100
)

disagreement_percentage = (
    disagreement_count
    /
    len(df)
    *
    100
)


print()
print("-" * 70)
print("AGREEMENT ANALYSIS")
print("-" * 70)

print(
    f"Agreement: "
    f"{agreement_count}"
)

print(
    f"Disagreement: "
    f"{disagreement_count}"
)

print(
    f"Agreement Percentage: "
    f"{agreement_percentage:.2f}%"
)

print(
    f"Disagreement Percentage: "
    f"{disagreement_percentage:.2f}%"
)


# ============================================================
# DECISION CHANGES
# ============================================================

softmax_to_cara_reliable = (
    softmax_unreliable_cara_reliable.sum()
)

softmax_to_cara_unreliable = (
    softmax_reliable_cara_unreliable.sum()
)


print()
print("-" * 70)
print("CARA DECISION CHANGES")
print("-" * 70)

print(
    "Softmax Unreliable → CARA Reliable:",
    int(softmax_to_cara_reliable)
)

print(
    "Softmax Reliable → CARA Unreliable:",
    int(softmax_to_cara_unreliable)
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = pd.DataFrame({

    "Metric": [

        "Total Images",

        "Overall Test Accuracy",

        "Softmax Reliable Predictions",

        "Softmax Coverage",

        "Softmax Reliable Accuracy",

        "Softmax Reliable Error",

        "CARA Reliable Predictions",

        "CARA Coverage",

        "CARA Reliable Accuracy",

        "CARA Reliable Error",

        "Change in Reliable Accuracy",

        "Change in Coverage",

        "Change in Reliable Error",

        "Agreement",

        "Disagreement",

        "Agreement Percentage",

        "Disagreement Percentage"

    ],

    "Value": [

        len(df),

        overall_accuracy,

        softmax_count,

        softmax_coverage,

        softmax_accuracy,

        softmax_error,

        cara_count,

        cara_coverage,

        cara_accuracy,

        cara_error,

        accuracy_change,

        coverage_change,

        error_change,

        agreement_count,

        disagreement_count,

        agreement_percentage,

        disagreement_percentage

    ]

})


os.makedirs(
    os.path.dirname(
        OUTPUT_FILE
    ),
    exist_ok=True
)

summary.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print()
print(
    "Results saved to:"
)

print(
    OUTPUT_FILE
)