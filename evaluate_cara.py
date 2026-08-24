import pandas as pd
import numpy as np


# ============================================================
# CARA EVALUATION
# ============================================================

INPUT_FILE = (
    "dataset/external/processed/"
    "cara_external_results.csv"
)

OUTPUT_FILE = (
    "dataset/external/processed/"
    "cara_evaluation_results.csv"
)


# ============================================================
# 1. LOAD RESULTS
# ============================================================

data = pd.read_csv(INPUT_FILE)

print("\n==========================================")
print("CARA EVALUATION")
print("==========================================")

print(
    "Total Images:",
    len(data)
)


# ============================================================
# 2. BASIC STATISTICS
# ============================================================

softmax_mean = data["Confidence"].mean()

cara_mean = data[
    "CARA_Reliability_Score"
].mean()

softmax_std = data["Confidence"].std()

cara_std = data[
    "CARA_Reliability_Score"
].std()


print("\n------------------------------------------")
print("CONFIDENCE STATISTICS")
print("------------------------------------------")

print(
    "Softmax Mean:",
    round(softmax_mean, 4)
)

print(
    "Softmax Std:",
    round(softmax_std, 4)
)

print(
    "CARA Mean:",
    round(cara_mean, 4)
)

print(
    "CARA Std:",
    round(cara_std, 4)
)


# ============================================================
# 3. RELIABLE / UNRELIABLE COUNTS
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


print("\n------------------------------------------")
print("RELIABILITY COUNTS")
print("------------------------------------------")

print(
    "Softmax Reliable:",
    softmax_reliable
)

print(
    "Softmax Unreliable:",
    softmax_unreliable
)

print(
    "CARA Reliable:",
    cara_reliable
)

print(
    "CARA Unreliable:",
    cara_unreliable
)


# ============================================================
# 4. RELIABILITY PERCENTAGES
# ============================================================

total = len(data)


softmax_reliable_pct = (
    softmax_reliable / total
) * 100


softmax_unreliable_pct = (
    softmax_unreliable / total
) * 100


cara_reliable_pct = (
    cara_reliable / total
) * 100


cara_unreliable_pct = (
    cara_unreliable / total
) * 100


print("\n------------------------------------------")
print("RELIABILITY PERCENTAGES")
print("------------------------------------------")

print(
    "Softmax Reliable %:",
    round(
        softmax_reliable_pct,
        2
    )
)

print(
    "Softmax Unreliable %:",
    round(
        softmax_unreliable_pct,
        2
    )
)

print(
    "CARA Reliable %:",
    round(
        cara_reliable_pct,
        2
    )
)

print(
    "CARA Unreliable %:",
    round(
        cara_unreliable_pct,
        2
    )
)


# ============================================================
# 5. IMPROVEMENT IN RELIABLE PREDICTIONS
# ============================================================

reliable_change = (
    cara_reliable_pct
    -
    softmax_reliable_pct
)


print("\n------------------------------------------")
print("RELIABILITY CHANGE")
print("------------------------------------------")

print(
    "Change in Reliable Predictions:",
    round(
        reliable_change,
        2
    ),
    "percentage points"
)


# ============================================================
# 6. CARA SCORE DISTRIBUTION
# ============================================================

score_ranges = [
    (0.0, 0.2),
    (0.2, 0.4),
    (0.4, 0.6),
    (0.6, 0.8),
    (0.8, 1.0)
]


print("\n------------------------------------------")
print("CARA SCORE DISTRIBUTION")
print("------------------------------------------")


for lower, upper in score_ranges:

    count = (
        (
            data[
                "CARA_Reliability_Score"
            ] >= lower
        )
        &
        (
            data[
                "CARA_Reliability_Score"
            ] < upper
        )
    ).sum()


    percentage = (
        count / total
    ) * 100


    print(
        f"{lower:.1f} - {upper:.1f}: "
        f"{count} images "
        f"({percentage:.2f}%)"
    )


# ============================================================
# 7. FACTOR CONTRIBUTION
# ============================================================

confidence_contribution = (
    0.40 *
    data["Confidence"].mean()
)

quality_contribution = (
    0.20 *
    data["Image_Quality"].mean()
)

class_contribution = (
    0.20 *
    data[
        "Class_Confidence_Normalized"
    ].mean()
)

stability_contribution = (
    0.20 *
    data["Stability_Score"].mean()
)


print("\n------------------------------------------")
print("CARA FACTOR CONTRIBUTION")
print("------------------------------------------")

print(
    "Prediction Confidence:",
    round(
        confidence_contribution,
        4
    )
)

print(
    "Image Quality:",
    round(
        quality_contribution,
        4
    )
)

print(
    "Class Confidence:",
    round(
        class_contribution,
        4
    )
)

print(
    "Confidence Stability:",
    round(
        stability_contribution,
        4
    )
)


# ============================================================
# 8. LOW-CONFIDENCE ANALYSIS
# ============================================================

low_confidence = data[
    data["Confidence"] < 0.50
]

low_confidence_count = len(
    low_confidence
)


cara_unreliable_low_conf = (
    low_confidence[
        "CARA_Status"
    ]
    == "Unreliable"
).sum()


print("\n------------------------------------------")
print("LOW CONFIDENCE ANALYSIS")
print("------------------------------------------")

print(
    "Softmax Confidence < 0.50:",
    low_confidence_count
)

print(
    "CARA marks these Unreliable:",
    cara_unreliable_low_conf
)


# ============================================================
# 9. HIGH-CONFIDENCE ANALYSIS
# ============================================================

high_confidence = data[
    data["Confidence"] >= 0.80
]

high_confidence_count = len(
    high_confidence
)


cara_reliable_high_conf = (
    high_confidence[
        "CARA_Status"
    ]
    == "Reliable"
).sum()


print("\n------------------------------------------")
print("HIGH CONFIDENCE ANALYSIS")
print("------------------------------------------")

print(
    "Softmax Confidence >= 0.80:",
    high_confidence_count
)

print(
    "CARA marks these Reliable:",
    cara_reliable_high_conf
)


# ============================================================
# 10. AGREEMENT BETWEEN METHODS
# ============================================================

agreement = (
    data["Softmax_Status"]
    ==
    data["CARA_Status"]
).sum()


disagreement = (
    data["Softmax_Status"]
    !=
    data["CARA_Status"]
).sum()


agreement_percentage = (
    agreement / total
) * 100


disagreement_percentage = (
    disagreement / total
) * 100


print("\n------------------------------------------")
print("SOFTMAX-CARA AGREEMENT")
print("------------------------------------------")

print(
    "Agreement:",
    agreement
)

print(
    "Disagreement:",
    disagreement
)

print(
    "Agreement Percentage:",
    round(
        agreement_percentage,
        2
    ),
    "%"
)

print(
    "Disagreement Percentage:",
    round(
        disagreement_percentage,
        2
    ),
    "%"
)


# ============================================================
# 11. SAVE EVALUATION RESULTS
# ============================================================

evaluation = pd.DataFrame({

    "Metric": [

        "Total Images",

        "Softmax Average Confidence",

        "CARA Average Reliability Score",

        "Softmax Reliable Percentage",

        "CARA Reliable Percentage",

        "Softmax Unreliable Percentage",

        "CARA Unreliable Percentage",

        "Softmax-CARA Agreement Percentage",

        "Softmax-CARA Disagreement Percentage"
    ],


    "Value": [

        total,

        softmax_mean,

        cara_mean,

        softmax_reliable_pct,

        cara_reliable_pct,

        softmax_unreliable_pct,

        cara_unreliable_pct,

        agreement_percentage,

        disagreement_percentage
    ]

})


evaluation.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n==========================================")
print("EVALUATION COMPLETE")
print("==========================================")

print(
    "\nResults saved to:"
)

print(
    OUTPUT_FILE
)