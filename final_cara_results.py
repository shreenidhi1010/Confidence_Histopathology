import pandas as pd
import os


# ============================================================
# FILE PATH
# ============================================================

CARA_FILE = (
    "dataset/external/processed/"
    "cara_external_results.csv"
)

OUTPUT_DIR = (
    "dataset/external/processed"
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(CARA_FILE)

total = len(df)


# ============================================================
# SOFTMAX STATISTICS
# ============================================================

softmax_mean = df["Confidence"].mean()
softmax_std = df["Confidence"].std()

softmax_reliable = (
    df["Softmax_Status"] == "Reliable"
).sum()

softmax_unreliable = (
    df["Softmax_Status"] == "Unreliable"
).sum()

softmax_reliable_pct = (
    softmax_reliable / total
) * 100

softmax_unreliable_pct = (
    softmax_unreliable / total
) * 100


# ============================================================
# CARA STATISTICS
# ============================================================

cara_mean = (
    df["CARA_Reliability_Score"].mean()
)

cara_std = (
    df["CARA_Reliability_Score"].std()
)

cara_reliable = (
    df["CARA_Status"] == "Reliable"
).sum()

cara_unreliable = (
    df["CARA_Status"] == "Unreliable"
).sum()

cara_reliable_pct = (
    cara_reliable / total
) * 100

cara_unreliable_pct = (
    cara_unreliable / total
) * 100


# ============================================================
# IMPROVEMENT
# ============================================================

reliability_improvement = (
    cara_reliable_pct
    -
    softmax_reliable_pct
)


score_improvement = (
    cara_mean
    -
    softmax_mean
)


# ============================================================
# AGREEMENT
# ============================================================

agreement = (
    df["Softmax_Status"]
    ==
    df["CARA_Status"]
).sum()

disagreement = (
    total - agreement
)

agreement_pct = (
    agreement / total
) * 100

disagreement_pct = (
    disagreement / total
) * 100


# ============================================================
# CREATE FINAL TABLE
# ============================================================

results = pd.DataFrame({

    "Metric": [

        "Total External Images",

        "Average Confidence / Score",

        "Standard Deviation",

        "Reliable Predictions",

        "Unreliable Predictions",

        "Reliable Percentage",

        "Unreliable Percentage",

    ],

    "Conventional Softmax": [

        total,

        round(
            softmax_mean,
            4
        ),

        round(
            softmax_std,
            4
        ),

        softmax_reliable,

        softmax_unreliable,

        round(
            softmax_reliable_pct,
            2
        ),

        round(
            softmax_unreliable_pct,
            2
        ),

    ],

    "Proposed CARA": [

        total,

        round(
            cara_mean,
            4
        ),

        round(
            cara_std,
            4
        ),

        cara_reliable,

        cara_unreliable,

        round(
            cara_reliable_pct,
            2
        ),

        round(
            cara_unreliable_pct,
            2
        ),

    ]

})


# ============================================================
# DISPLAY
# ============================================================

print("\n")
print("=" * 70)
print("FINAL CARA RESULTS")
print("=" * 70)

print(
    results.to_string(
        index=False
    )
)


# ============================================================
# ADDITIONAL RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("CARA IMPROVEMENT")
print("=" * 70)

print(
    f"Increase in Average Score : "
    f"{score_improvement:.4f}"
)

print(
    f"Increase in Reliable Predictions : "
    f"{reliability_improvement:.2f} "
    f"percentage points"
)

print(
    f"Softmax-CARA Agreement : "
    f"{agreement_pct:.2f}%"
)

print(
    f"Softmax-CARA Disagreement : "
    f"{disagreement_pct:.2f}%"
)


# ============================================================
# SAVE CSV
# ============================================================

output_file = os.path.join(
    OUTPUT_DIR,
    "final_cara_results.csv"
)

results.to_csv(
    output_file,
    index=False
)


print("\n")
print(
    "Final results saved to:"
)

print(
    output_file
)

print("\n")
print("=" * 70)
print("FINAL RESULTS COMPLETE")
print("=" * 70)