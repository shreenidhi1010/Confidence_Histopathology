import pandas as pd
import numpy as np


# ============================================================
# FILE
# ============================================================

FILE = (
    "dataset/external/processed/"
    "cara_external_results.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(FILE)

total = len(df)

print("\n")
print("=" * 70)
print("RELIABILITY EFFECTIVENESS EVALUATION")
print("=" * 70)

print(f"Total External Images: {total}")


# ============================================================
# THRESHOLDS
# ============================================================

SOFTMAX_THRESHOLD = 0.80

cara_threshold = df[
    "CARA_Reliability_Score"
].median()


print("\n")
print("------------------------------------------")
print("THRESHOLDS")
print("------------------------------------------")

print(
    f"Softmax Threshold : "
    f"{SOFTMAX_THRESHOLD}"
)

print(
    f"CARA Adaptive Threshold : "
    f"{cara_threshold:.4f}"
)


# ============================================================
# CREATE RELIABILITY LABELS
# ============================================================

df["Softmax_Reliable"] = (
    df["Confidence"]
    >= SOFTMAX_THRESHOLD
)

df["CARA_Reliable"] = (
    df["CARA_Reliability_Score"]
    >= cara_threshold
)


# ============================================================
# AGREEMENT MATRIX
# ============================================================

softmax_reliable_cara_reliable = (
    (df["Softmax_Reliable"] == True) &
    (df["CARA_Reliable"] == True)
).sum()


softmax_reliable_cara_unreliable = (
    (df["Softmax_Reliable"] == True) &
    (df["CARA_Reliable"] == False)
).sum()


softmax_unreliable_cara_reliable = (
    (df["Softmax_Reliable"] == False) &
    (df["CARA_Reliable"] == True)
).sum()


softmax_unreliable_cara_unreliable = (
    (df["Softmax_Reliable"] == False) &
    (df["CARA_Reliable"] == False)
).sum()


# ============================================================
# DISPLAY AGREEMENT MATRIX
# ============================================================

print("\n")
print("------------------------------------------")
print("SOFTMAX vs CARA RELIABILITY MATRIX")
print("------------------------------------------")

print(
    f"Softmax Reliable + CARA Reliable     : "
    f"{softmax_reliable_cara_reliable}"
)

print(
    f"Softmax Reliable + CARA Unreliable   : "
    f"{softmax_reliable_cara_unreliable}"
)

print(
    f"Softmax Unreliable + CARA Reliable   : "
    f"{softmax_unreliable_cara_reliable}"
)

print(
    f"Softmax Unreliable + CARA Unreliable : "
    f"{softmax_unreliable_cara_unreliable}"
)


# ============================================================
# AGREEMENT
# ============================================================

agreement = (
    softmax_reliable_cara_reliable
    +
    softmax_unreliable_cara_unreliable
)

disagreement = (
    total - agreement
)

agreement_percentage = (
    agreement / total
) * 100

disagreement_percentage = (
    disagreement / total
) * 100


print("\n")
print("------------------------------------------")
print("AGREEMENT ANALYSIS")
print("------------------------------------------")

print(
    f"Agreement    : {agreement}"
)

print(
    f"Disagreement : {disagreement}"
)

print(
    f"Agreement %  : "
    f"{agreement_percentage:.2f}%"
)

print(
    f"Disagreement % : "
    f"{disagreement_percentage:.2f}%"
)


# ============================================================
# CARA DECISION CHANGE
# ============================================================

changed_to_reliable = (
    softmax_unreliable_cara_reliable
)

changed_to_unreliable = (
    softmax_reliable_cara_unreliable
)


print("\n")
print("------------------------------------------")
print("CARA DECISION CHANGES")
print("------------------------------------------")

print(
    "Softmax Unreliable → CARA Reliable : "
    f"{changed_to_reliable}"
)

print(
    "Softmax Reliable → CARA Unreliable : "
    f"{changed_to_unreliable}"
)


# ============================================================
# PERCENTAGES
# ============================================================

changed_to_reliable_pct = (
    changed_to_reliable / total
) * 100

changed_to_unreliable_pct = (
    changed_to_unreliable / total
) * 100


print("\n")
print("------------------------------------------")
print("DECISION CHANGE PERCENTAGES")
print("------------------------------------------")

print(
    f"Unreliable → Reliable : "
    f"{changed_to_reliable_pct:.2f}%"
)

print(
    f"Reliable → Unreliable : "
    f"{changed_to_unreliable_pct:.2f}%"
)


# ============================================================
# SAVE
# ============================================================

output = pd.DataFrame({

    "Metric": [

        "Total Images",

        "Softmax Reliable + CARA Reliable",

        "Softmax Reliable + CARA Unreliable",

        "Softmax Unreliable + CARA Reliable",

        "Softmax Unreliable + CARA Unreliable",

        "Agreement",

        "Disagreement",

        "Agreement Percentage",

        "Disagreement Percentage",

        "Changed to Reliable",

        "Changed to Unreliable"

    ],

    "Value": [

        total,

        softmax_reliable_cara_reliable,

        softmax_reliable_cara_unreliable,

        softmax_unreliable_cara_reliable,

        softmax_unreliable_cara_unreliable,

        agreement,

        disagreement,

        round(
            agreement_percentage,
            2
        ),

        round(
            disagreement_percentage,
            2
        ),

        changed_to_reliable,

        changed_to_unreliable

    ]

})


output_file = (
    "dataset/external/processed/"
    "reliability_effectiveness.csv"
)

output.to_csv(
    output_file,
    index=False
)


print("\n")
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print(
    "Results saved to:"
)

print(output_file)