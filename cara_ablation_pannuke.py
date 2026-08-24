import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "dataset/processed/cara/cara_pannuke_results.csv"

OUTPUT_DIR = "dataset/processed/cara"

OUTPUT_FILE = (
    "dataset/processed/cara/cara_ablation_results.csv"
)


# ============================================================
# LOAD RESULTS
# ============================================================

df = pd.read_csv(INPUT_FILE)

print()
print("=" * 70)
print("CARA ABLATION STUDY")
print("=" * 70)

print("Total Images:", len(df))


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Actual_Label",
    "Predicted_Label",
    "Prediction_Confidence",
    "Image_Quality",
    "Class_Confidence_Normalized",
    "Prediction_Stability"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )


# ============================================================
# ACTUAL CORRECTNESS
# ============================================================

df["Correct"] = (
    df["Actual_Label"]
    ==
    df["Predicted_Label"]
)


# ============================================================
# FACTORS
# ============================================================

P = df["Prediction_Confidence"].values

Q = df["Image_Quality"].values

C = df[
    "Class_Confidence_Normalized"
].values

S = df[
    "Prediction_Stability"
].values


# ============================================================
# THRESHOLD
# ============================================================

# Use the validation-selected CARA threshold
CARA_THRESHOLD = 0.80


# ============================================================
# FUNCTION TO EVALUATE A SCORE
# ============================================================

def evaluate_score(
    name,
    score
):

    score = np.clip(
        score,
        0,
        1
    )

    reliable = (
        score >= CARA_THRESHOLD
    )

    reliable_count = int(
        np.sum(reliable)
    )

    unreliable_count = (
        len(score)
        -
        reliable_count
    )

    coverage = (
        reliable_count
        /
        len(score)
        *
        100
    )

    if reliable_count > 0:

        reliable_accuracy = (
            np.mean(
                df.loc[
                    reliable,
                    "Correct"
                ]
            )
            *
            100
        )

    else:

        reliable_accuracy = 0

    risk = (
        100
        -
        reliable_accuracy
    )

    return {

        "Method": name,

        "Average_Score": np.mean(score),

        "Reliable": reliable_count,

        "Unreliable": unreliable_count,

        "Coverage": coverage,

        "Reliable_Accuracy":
            reliable_accuracy,

        "Risk":
            risk
    }


# ============================================================
# ABLATION 1
# SOFTMAX / PREDICTION CONFIDENCE ONLY
# ============================================================

softmax_score = P

result_softmax = evaluate_score(
    "Prediction Confidence Only",
    softmax_score
)


# ============================================================
# ABLATION 2
# PREDICTION CONFIDENCE + IMAGE QUALITY
# ============================================================

pq_score = (
    (0.40 * P)
    +
    (0.20 * Q)
) / 0.60


result_pq = evaluate_score(
    "Prediction Confidence + Image Quality",
    pq_score
)


# ============================================================
# ABLATION 3
# PREDICTION CONFIDENCE + CLASS CONFIDENCE
# ============================================================

pc_score = (
    (0.40 * P)
    +
    (0.25 * C)
) / 0.65


result_pc = evaluate_score(
    "Prediction Confidence + Class Confidence",
    pc_score
)


# ============================================================
# ABLATION 4
# PREDICTION CONFIDENCE + STABILITY
# ============================================================

ps_score = (
    (0.40 * P)
    +
    (0.15 * S)
) / 0.55


result_ps = evaluate_score(
    "Prediction Confidence + Stability",
    ps_score
)


# ============================================================
# ABLATION 5
# FULL CARA
# ============================================================

full_cara_score = (

    0.40 * P

    +

    0.20 * Q

    +

    0.25 * C

    +

    0.15 * S

)


result_full = evaluate_score(
    "Full CARA",
    full_cara_score
)


# ============================================================
# COMBINE RESULTS
# ============================================================

results = [

    result_softmax,

    result_pq,

    result_pc,

    result_ps,

    result_full
]


results_df = pd.DataFrame(
    results
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("-" * 70)
print("ABLATION RESULTS")
print("-" * 70)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.2f}"
    )
)


# ============================================================
# SAVE
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print()
print("=" * 70)
print("ABLATION STUDY COMPLETE")
print("=" * 70)

print()
print(
    "Results saved to:"
)

print(
    OUTPUT_FILE
)