import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import mobilenet_v3_small


# ============================================================
# CONFIGURATION
# ============================================================

VAL_X_PATH = "dataset/processed/X_val.npy"
VAL_Y_PATH = "dataset/processed/y_val.npy"

TEST_X_PATH = "dataset/processed/X_test.npy"
TEST_Y_PATH = "dataset/processed/y_test.npy"

CLASS_NAMES_PATH = "dataset/processed/class_names.npy"

MODEL_PATH = "models/mobilenetv3.pth"

OUTPUT_DIR = "dataset/processed/cara/mobilenetv3"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

SOFTMAX_THRESHOLD_PATH = (
    OUTPUT_DIR +
    "/softmax_threshold.npy"
)

CARA_THRESHOLD_PATH = (
    OUTPUT_DIR +
    "/cara_threshold.npy"
)

RESULT_FILE = (
    OUTPUT_DIR +
    "/mobilenetv3_cara_results.csv"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(
    "Using Device:",
    device
)


# ============================================================
# LOAD DATA
# ============================================================

X_val = np.load(
    VAL_X_PATH
)

y_val = np.load(
    VAL_Y_PATH
)

X_test = np.load(
    TEST_X_PATH
)

y_test = np.load(
    TEST_Y_PATH
)

print(
    "Total Validation Images:",
    len(X_val)
)

print(
    "Total Test Images:",
    len(X_test)
)


# ============================================================
# LOAD CLASS NAMES
# ============================================================

if os.path.exists(
    CLASS_NAMES_PATH
):

    class_names = np.load(
        CLASS_NAMES_PATH,
        allow_pickle=True
    )

else:

    class_names = np.array([

        "Adrenal_gland",
        "Bile-duct",
        "Bladder",
        "Breast",
        "Cervix",
        "Colon",
        "Esophagus",
        "HeadNeck",
        "Kidney",
        "Liver",
        "Lung",
        "Ovarian",
        "Pancreatic",
        "Prostate",
        "Skin",
        "Stomach",
        "Testis",
        "Thyroid",
        "Uterus"

    ])


NUM_CLASSES = len(
    class_names
)

print(
    "Number of Classes:",
    NUM_CLASSES
)


# ============================================================
# LOAD MOBILENETV3
#
# MUST MATCH train_mobilenetv3.py
# ============================================================

model = mobilenet_v3_small(
    weights=None
)

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    NUM_CLASSES
)


# ============================================================
# LOAD SAVED MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)


# Your training script saves:
# torch.save(model.state_dict(), MODEL_PATH)

if isinstance(
    checkpoint,
    dict
):

    if "model_state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

    elif "state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint[
                "state_dict"
            ]
        )

    else:

        model.load_state_dict(
            checkpoint
        )

else:

    model.load_state_dict(
        checkpoint
    )


model = model.to(
    device
)

model.eval()


print(
    "MobileNetV3 Model Loaded Successfully!"
)


# ============================================================
# IMAGE PREPARATION
#
# IMPORTANT:
# THIS MUST MATCH train_mobilenetv3.py
#
# Training does:
# image -> tensor -> HWC to CHW
#
# Training DOES NOT:
# - divide by 255
# - resize
# - ImageNet normalize
# ============================================================

def prepare_batch(
    images
):

    tensors = []

    for image in images:

        image = np.asarray(
            image
        ).astype(
            np.float32
        )

        # ----------------------------------------
        # HWC -> CHW
        # ----------------------------------------

        if image.ndim == 3:

            if image.shape[-1] == 3:

                image = np.transpose(
                    image,
                    (2, 0, 1)
                )

        # ----------------------------------------
        # Convert to tensor
        # ----------------------------------------

        tensor = torch.tensor(
            image,
            dtype=torch.float32
        )

        tensors.append(
            tensor
        )

    # ----------------------------------------
    # Stack batch
    # ----------------------------------------

    batch = torch.stack(
        tensors,
        dim=0
    )

    return batch.to(
        device
    )


# ============================================================
# GET MODEL PREDICTIONS
# ============================================================

def get_predictions(
    X
):

    predictions = []

    confidences = []

    probabilities = []

    batch_size = 32

    with torch.no_grad():

        for start in range(
            0,
            len(X),
            batch_size
        ):

            batch = X[
                start:
                start + batch_size
            ]

            batch_tensor = prepare_batch(
                batch
            )

            outputs = model(
                batch_tensor
            )

            probs = F.softmax(
                outputs,
                dim=1
            )

            confidence, prediction = torch.max(
                probs,
                dim=1
            )

            predictions.extend(
                prediction
                .cpu()
                .numpy()
            )

            confidences.extend(
                confidence
                .cpu()
                .numpy()
            )

            probabilities.extend(
                probs
                .cpu()
                .numpy()
            )

    return (

        np.array(
            predictions
        ),

        np.array(
            confidences
        ),

        np.array(
            probabilities
        )

    )


# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

print()
print(
    "Calculating validation predictions..."
)


(
    val_predictions,
    val_confidences,
    val_probabilities

) = get_predictions(
    X_val
)


# ============================================================
# VALIDATION ACCURACY
# ============================================================

validation_accuracy = np.mean(
    val_predictions ==
    y_val
)

print(
    "Validation Accuracy:",
    f"{validation_accuracy:.4f}"
)

print(
    "Average Validation Confidence:",
    f"{np.mean(val_confidences):.4f}"
)


# ============================================================
# VALIDATION CLASS-WISE CONFIDENCE
# ============================================================

class_mean_confidence = np.zeros(
    NUM_CLASSES
)

class_std_confidence = np.zeros(
    NUM_CLASSES
)


for c in range(
    NUM_CLASSES
):

    mask = (
        val_predictions == c
    )

    if np.sum(mask) > 0:

        class_mean_confidence[c] = (
            np.mean(
                val_confidences[
                    mask
                ]
            )
        )

        class_std_confidence[c] = (
            np.std(
                val_confidences[
                    mask
                ]
            )
        )

    else:

        class_mean_confidence[c] = (
            np.mean(
                val_confidences
            )
        )

        class_std_confidence[c] = (
            np.std(
                val_confidences
            )
        )


# Prevent zero standard deviation

class_std_confidence = np.maximum(
    class_std_confidence,
    0.01
)


print()
print(
    "Class-wise confidence statistics calculated."
)


# ============================================================
# SOFTMAX THRESHOLD SELECTION
#
# Criterion:
# Highest reliable prediction accuracy
# with at least 50% validation coverage.
# ============================================================

thresholds = np.arange(
    0.50,
    0.951,
    0.05
)

best_softmax_threshold = None

best_softmax_accuracy = -1

best_softmax_coverage = 0


print()
print(
    "=========================================="
)

print(
    "MOBILENETV3 SOFTMAX THRESHOLD SELECTION"
)

print(
    "=========================================="
)

print(
    "Threshold   Coverage   Reliable Accuracy"
)


for threshold in thresholds:

    reliable = (
        val_confidences >=
        threshold
    )

    reliable_count = np.sum(
        reliable
    )

    coverage = (
        reliable_count /
        len(val_confidences)
        *
        100
    )

    if reliable_count > 0:

        reliable_accuracy = (
            np.mean(
                val_predictions[
                    reliable
                ]
                ==
                y_val[
                    reliable
                ]
            )
            *
            100
        )

    else:

        reliable_accuracy = 0.0


    print(
        f"{threshold:.2f}"
        f"        "
        f"{coverage:.2f}"
        f"       "
        f"{reliable_accuracy:.2f}"
    )


    # At least 50% coverage

    if coverage >= 50:

        if (
            reliable_accuracy >
            best_softmax_accuracy
        ):

            best_softmax_accuracy = (
                reliable_accuracy
            )

            best_softmax_threshold = (
                threshold
            )

            best_softmax_coverage = (
                coverage
            )


# Safety fallback

if best_softmax_threshold is None:

    best_softmax_threshold = 0.75


print()
print(
    "Selected Softmax Threshold:",
    f"{best_softmax_threshold:.2f}"
)

print(
    "Validation Coverage:",
    f"{best_softmax_coverage:.2f}%"
)

print(
    "Reliable Accuracy:",
    f"{best_softmax_accuracy:.2f}%"
)


# ============================================================
# SAVE SOFTMAX THRESHOLD
# ============================================================

np.save(
    SOFTMAX_THRESHOLD_PATH,
    best_softmax_threshold
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

print()
print(
    "Calculating MobileNetV3 test predictions..."
)


(
    test_predictions,
    test_confidences,
    test_probabilities

) = get_predictions(
    X_test
)


# ============================================================
# OVERALL TEST ACCURACY
# ============================================================

test_accuracy = np.mean(
    test_predictions ==
    y_test
)


# ============================================================
# IMAGE QUALITY
# ============================================================

def calculate_image_quality(
    image
):

    image = np.asarray(
        image
    ).astype(
        np.float32
    )

    # ----------------------------------------
    # IMPORTANT:
    # Dataset values are kept consistent
    # with the training representation.
    # If already normalized, don't divide again.
    # ----------------------------------------

    if image.max() > 1.0:

        image_for_quality = (
            image / 255.0
        )

    else:

        image_for_quality = (
            image
        )


    # ----------------------------------------
    # Convert HWC -> grayscale
    # ----------------------------------------

    if image_for_quality.ndim == 3:

        if (
            image_for_quality.shape[-1]
            == 3
        ):

            gray = (

                0.299 *
                image_for_quality[:, :, 0]

                +

                0.587 *
                image_for_quality[:, :, 1]

                +

                0.114 *
                image_for_quality[:, :, 2]

            )

        else:

            gray = np.mean(
                image_for_quality,
                axis=0
            )

    else:

        gray = image_for_quality


    # ----------------------------------------
    # Contrast
    # ----------------------------------------

    contrast = np.std(
        gray
    )

    contrast_score = np.clip(
        contrast / 0.25,
        0,
        1
    )


    # ----------------------------------------
    # Focus / Gradient
    # ----------------------------------------

    gx = np.diff(
        gray,
        axis=1
    )

    gy = np.diff(
        gray,
        axis=0
    )

    gradient_strength = (

        np.mean(
            np.abs(gx)
        )

        +

        np.mean(
            np.abs(gy)
        )

    ) / 2.0


    focus_score = np.clip(
        gradient_strength / 0.20,
        0,
        1
    )


    # ----------------------------------------
    # Tissue coverage
    # ----------------------------------------

    tissue_ratio = np.mean(
        gray < 0.95
    )

    tissue_score = np.clip(
        tissue_ratio / 0.50,
        0,
        1
    )


    # ----------------------------------------
    # Combined quality
    # ----------------------------------------

    quality = (

        0.40 *
        contrast_score

        +

        0.40 *
        focus_score

        +

        0.20 *
        tissue_score

    )


    return float(
        np.clip(
            quality,
            0,
            1
        )
    )


print()
print(
    "Calculating image quality..."
)


test_image_quality = np.array([

    calculate_image_quality(
        image
    )

    for image in X_test

])


# ============================================================
# VALIDATION IMAGE QUALITY
# ============================================================

print()
print(
    "Calculating validation image quality..."
)


val_image_quality = np.array([

    calculate_image_quality(
        image
    )

    for image in X_val

])


# ============================================================
# CLASS CONFIDENCE
# ============================================================

test_class_confidence = np.array([

    class_mean_confidence[
        pred
    ]

    for pred in test_predictions

])


val_class_confidence = np.array([

    class_mean_confidence[
        pred
    ]

    for pred in val_predictions

])


# ============================================================
# NORMALIZE CLASS CONFIDENCE
# ============================================================

min_class_confidence = np.min(
    class_mean_confidence
)

max_class_confidence = np.max(
    class_mean_confidence
)


if (
    max_class_confidence -
    min_class_confidence
) > 0:

    test_class_confidence_normalized = (

        test_class_confidence -
        min_class_confidence

    ) / (

        max_class_confidence -
        min_class_confidence

    )

else:

    test_class_confidence_normalized = (
        np.ones(
            len(test_class_confidence)
        )
    )


# ============================================================
# PREDICTION STABILITY
# ============================================================

print()
print(
    "Calculating prediction stability..."
)


test_confidence_std = np.array([

    class_std_confidence[
        pred
    ]

    for pred in test_predictions

])


test_stability = (
    1.0 /
    (
        1.0 +
        test_confidence_std
    )
)


test_stability = np.clip(
    test_stability,
    0,
    1
)


# ============================================================
# CARA WEIGHTS
# ============================================================

W_P = 0.40

W_Q = 0.20

W_C = 0.25

W_S = 0.15


print()
print(
    "CARA Factors:"
)

print(
    "Prediction Confidence Weight:",
    W_P
)

print(
    "Image Quality Weight:",
    W_Q
)

print(
    "Class Confidence Weight:",
    W_C
)

print(
    "Prediction Stability Weight:",
    W_S
)


# ============================================================
# CARA SCORE
# ============================================================

cara_scores = (

    W_P *
    test_confidences

    +

    W_Q *
    test_image_quality

    +

    W_C *
    test_class_confidence_normalized

    +

    W_S *
    test_stability

)


cara_scores = np.clip(
    cara_scores,
    0,
    1
)


# ============================================================
# CARA THRESHOLD SELECTION
#
# Calculate CARA scores on validation set
# using the SAME formula.
# ============================================================

val_class_confidence_normalized = (

    val_class_confidence -
    min_class_confidence

) / (

    max_class_confidence -
    min_class_confidence
    + 1e-8

)


val_confidence_std = np.array([

    class_std_confidence[
        pred
    ]

    for pred in val_predictions

])


val_stability = (
    1.0 /
    (
        1.0 +
        val_confidence_std
    )
)


val_stability = np.clip(
    val_stability,
    0,
    1
)


val_cara_scores = (

    W_P *
    val_confidences

    +

    W_Q *
    val_image_quality

    +

    W_C *
    val_class_confidence_normalized

    +

    W_S *
    val_stability

)


val_cara_scores = np.clip(
    val_cara_scores,
    0,
    1
)


# ============================================================
# CARA THRESHOLD SELECTION
# ============================================================

best_cara_threshold = None

best_cara_accuracy = -1

best_cara_coverage = 0


print()
print(
    "=========================================="
)

print(
    "MOBILENETV3 CARA THRESHOLD SELECTION"
)

print(
    "=========================================="
)

print(
    "Threshold   Coverage   Reliable Accuracy"
)


for threshold in thresholds:

    reliable = (
        val_cara_scores >=
        threshold
    )

    reliable_count = np.sum(
        reliable
    )

    coverage = (

        reliable_count /
        len(val_cara_scores)
        *
        100

    )


    if reliable_count > 0:

        reliable_accuracy = (

            np.mean(

                val_predictions[
                    reliable
                ]

                ==

                y_val[
                    reliable
                ]

            )

            *

            100

        )

    else:

        reliable_accuracy = 0.0


    print(
        f"{threshold:.2f}"
        f"        "
        f"{coverage:.2f}"
        f"       "
        f"{reliable_accuracy:.2f}"
    )


    # Require at least 50% coverage

    if coverage >= 50:

        if (
            reliable_accuracy >
            best_cara_accuracy
        ):

            best_cara_accuracy = (
                reliable_accuracy
            )

            best_cara_threshold = (
                threshold
            )

            best_cara_coverage = (
                coverage
            )


# Safety fallback

if best_cara_threshold is None:

    best_cara_threshold = 0.65


print()
print(
    "Selected CARA Threshold:",
    f"{best_cara_threshold:.2f}"
)

print(
    "Validation Coverage:",
    f"{best_cara_coverage:.2f}%"
)

print(
    "Reliable Accuracy:",
    f"{best_cara_accuracy:.2f}%"
)


# ============================================================
# SAVE CARA THRESHOLD
# ============================================================

np.save(
    CARA_THRESHOLD_PATH,
    best_cara_threshold
)


# ============================================================
# FINAL SOFTMAX DECISION
# ============================================================

softmax_reliable = (

    test_confidences >=
    best_softmax_threshold

)


softmax_reliable_count = int(
    np.sum(
        softmax_reliable
    )
)


softmax_unreliable_count = (

    len(test_confidences)

    -

    softmax_reliable_count

)


softmax_coverage = (

    softmax_reliable_count /
    len(test_confidences)
    *
    100

)


softmax_reliable_accuracy = (

    np.mean(

        test_predictions[
            softmax_reliable
        ]

        ==

        y_test[
            softmax_reliable
        ]

    )

    *

    100

    if softmax_reliable_count > 0

    else 0

)


softmax_risk = (
    100 -
    softmax_reliable_accuracy
)


# ============================================================
# FINAL CARA DECISION
# ============================================================

cara_reliable = (

    cara_scores >=
    best_cara_threshold

)


cara_reliable_count = int(
    np.sum(
        cara_reliable
    )
)


cara_unreliable_count = (

    len(cara_scores)

    -

    cara_reliable_count

)


cara_coverage = (

    cara_reliable_count /
    len(cara_scores)
    *
    100

)


cara_reliable_accuracy = (

    np.mean(

        test_predictions[
            cara_reliable
        ]

        ==

        y_test[
            cara_reliable
        ]

    )

    *

    100

    if cara_reliable_count > 0

    else 0

)


cara_risk = (
    100 -
    cara_reliable_accuracy
)


# ============================================================
# EFFECTIVENESS
# ============================================================

accuracy_change = (

    cara_reliable_accuracy -
    softmax_reliable_accuracy

)


coverage_change = (

    cara_coverage -
    softmax_coverage

)


risk_reduction = (

    softmax_risk -
    cara_risk

)


# ============================================================
# AGREEMENT
# ============================================================

agreement = (
    softmax_reliable ==
    cara_reliable
)


agreement_count = int(
    np.sum(
        agreement
    )
)


disagreement_count = (

    len(agreement)
    -
    agreement_count

)


agreement_percentage = (

    agreement_count /
    len(agreement)
    *
    100

)


# ============================================================
# RESULTS
# ============================================================

print()
print(
    "======================================================================"
)

print(
    "MOBILENETV3 + CARA RESULTS"
)

print(
    "======================================================================"
)

print(
    f"Overall Test Accuracy: "
    f"{test_accuracy:.4f}"
)


# ------------------------------------------------------------
# SOFTMAX
# ------------------------------------------------------------

print()
print(
    "SOFTMAX"
)

print(
    f"Threshold: "
    f"{best_softmax_threshold:.2f}"
)

print(
    f"Average Confidence: "
    f"{np.mean(test_confidences):.4f}"
)

print(
    f"Reliable: "
    f"{softmax_reliable_count}"
)

print(
    f"Unreliable: "
    f"{softmax_unreliable_count}"
)

print(
    f"Coverage: "
    f"{softmax_coverage:.2f}%"
)

print(
    f"Reliable Accuracy: "
    f"{softmax_reliable_accuracy:.2f}%"
)

print(
    f"Risk: "
    f"{softmax_risk:.2f}%"
)


# ------------------------------------------------------------
# CARA
# ------------------------------------------------------------

print()
print(
    "CARA"
)

print(
    f"Threshold: "
    f"{best_cara_threshold:.2f}"
)

print(
    f"Average CARA Score: "
    f"{np.mean(cara_scores):.4f}"
)

print(
    f"Reliable: "
    f"{cara_reliable_count}"
)

print(
    f"Unreliable: "
    f"{cara_unreliable_count}"
)

print(
    f"Coverage: "
    f"{cara_coverage:.2f}%"
)

print(
    f"Reliable Accuracy: "
    f"{cara_reliable_accuracy:.2f}%"
)

print(
    f"Risk: "
    f"{cara_risk:.2f}%"
)


# ------------------------------------------------------------
# EFFECTIVENESS
# ------------------------------------------------------------

print()
print(
    "CARA EFFECTIVENESS"
)

print(
    f"Reliable Accuracy Change: "
    f"{accuracy_change:.2f} percentage points"
)

print(
    f"Coverage Change: "
    f"{coverage_change:.2f} percentage points"
)

print(
    f"Risk Reduction: "
    f"{risk_reduction:.2f} percentage points"
)


# ------------------------------------------------------------
# AGREEMENT
# ------------------------------------------------------------

print()
print(
    "SOFTMAX-CARA AGREEMENT"
)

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


# ============================================================
# SAVE DETAILED RESULTS
# ============================================================

results = pd.DataFrame({

    "Image":
        np.arange(
            1,
            len(X_test) + 1
        ),

    "Actual_Label":
        y_test,

    "Predicted_Label":
        test_predictions,

    "Prediction_Confidence":
        test_confidences,

    "Image_Quality":
        test_image_quality,

    "Class_Confidence":
        test_class_confidence,

    "Class_Confidence_Normalized":
        test_class_confidence_normalized,

    "Prediction_Stability":
        test_stability,

    "CARA_Reliability_Score":
        cara_scores,

    "Softmax_Status":
        np.where(
            softmax_reliable,
            "Reliable",
            "Unreliable"
        ),

    "CARA_Status":
        np.where(
            cara_reliable,
            "Reliable",
            "Unreliable"
        )

})


results.to_csv(
    RESULT_FILE,
    index=False
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print(
    "Results saved to:"
)

print(
    RESULT_FILE
)

print()
print(
    "=============================git status========================================="
)

print(
    "MOBILENETV3 CARA EVALUATION COMPLETE"
)

print(
    "======================================================================"
)