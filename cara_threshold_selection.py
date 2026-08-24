import os
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import resnet18
from PIL import Image
import cv2

# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VAL_IMAGES = "dataset/processed/X_val.npy"
VAL_LABELS = "dataset/processed/y_val.npy"
MODEL_PATH = "models/resnet18.pth"

NUM_CLASSES = 19

# CARA weights
W_PRED = 0.40
W_QUALITY = 0.20
W_CLASS = 0.25
W_STABILITY = 0.15

# Candidate CARA thresholds
THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90
]

# Minimum validation coverage
MIN_COVERAGE = 0.50


# ============================================================
# LOAD DATA
# ============================================================

print("Using Device:", DEVICE)

X_val = np.load(VAL_IMAGES)
y_val = np.load(VAL_LABELS)

print("Total Validation Images:", len(X_val))
print("Number of Classes:", NUM_CLASSES)


# ============================================================
# LOAD MODEL
# ============================================================

model = resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model = model.to(DEVICE)
model.eval()

print("ResNet18 Model Loaded Successfully!")


# ============================================================
# IMAGE QUALITY SCORE
# ============================================================

def calculate_image_quality(image):
    """
    Estimate image quality using:
    - contrast
    - sharpness
    - intensity consistency

    Output normalized to [0,1].
    """

    img = image.copy()

    # Ensure uint8
    if img.dtype != np.uint8:
        if img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # -------------------------
    # Contrast
    # -------------------------
    contrast = np.std(gray)

    contrast_score = np.clip(
        contrast / 64.0,
        0,
        1
    )

    # -------------------------
    # Sharpness
    # -------------------------
    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    sharpness = laplacian.var()

    sharpness_score = np.clip(
        sharpness / 500.0,
        0,
        1
    )

    # -------------------------
    # Intensity consistency
    # -------------------------
    mean_intensity = np.mean(gray)

    intensity_score = 1.0 - abs(
        mean_intensity - 127.5
    ) / 127.5

    intensity_score = np.clip(
        intensity_score,
        0,
        1
    )

    # Combined quality
    quality = (
        0.4 * contrast_score +
        0.4 * sharpness_score +
        0.2 * intensity_score
    )

    return float(np.clip(quality, 0, 1))


# ============================================================
# GET MODEL PREDICTIONS
# ============================================================

all_predictions = []
all_confidences = []
all_quality = []

print("\nCalculating validation predictions...")

with torch.no_grad():

    for i in range(len(X_val)):

        image = X_val[i]

        # -------------------------
        # Image quality
        # -------------------------
        quality = calculate_image_quality(image)

        all_quality.append(quality)

        # -------------------------
        # Convert image
        # -------------------------
        tensor = torch.tensor(
            image,
            dtype=torch.float32
        )

        # Handle image range
        if tensor.max() > 1:
            tensor = tensor / 255.0

        # HWC -> CHW
        tensor = tensor.permute(2, 0, 1)

        # Add batch dimension
        tensor = tensor.unsqueeze(0).to(DEVICE)

        # -------------------------
        # Prediction
        # -------------------------
        output = model(tensor)

        probabilities = F.softmax(
            output,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

        all_predictions.append(
            prediction.item()
        )

        all_confidences.append(
            confidence.item()
        )


all_predictions = np.array(all_predictions)
all_confidences = np.array(all_confidences)
all_quality = np.array(all_quality)


# ============================================================
# CLASS-WISE CONFIDENCE
# ============================================================

class_confidence = np.zeros(NUM_CLASSES)

global_mean = np.mean(all_confidences)

for c in range(NUM_CLASSES):

    indices = (
        all_predictions == c
    )

    if np.sum(indices) > 0:

        class_confidence[c] = np.mean(
            all_confidences[indices]
        )

    else:

        class_confidence[c] = global_mean


# Normalize class confidence
class_min = class_confidence.min()
class_max = class_confidence.max()

if class_max > class_min:

    class_confidence_normalized = (
        (class_confidence - class_min)
        /
        (class_max - class_min)
    )

else:

    class_confidence_normalized = np.ones(
        NUM_CLASSES
    )


# ============================================================
# CONFIDENCE STABILITY
# ============================================================

# Approximate stability using confidence
# relative to class-level confidence.

stability_scores = []

for i in range(len(all_confidences)):

    pred = all_predictions[i]

    class_conf = class_confidence[pred]

    difference = abs(
        all_confidences[i] - class_conf
    )

    stability = 1.0 - difference

    stability_scores.append(
        np.clip(stability, 0, 1)
    )


stability_scores = np.array(
    stability_scores
)


# ============================================================
# CARA SCORE
# ============================================================

cara_scores = []

for i in range(len(all_confidences)):

    prediction_confidence = (
        all_confidences[i]
    )

    quality = all_quality[i]

    class_score = (
        class_confidence_normalized[
            all_predictions[i]
        ]
    )

    stability = stability_scores[i]

    cara = (
        W_PRED * prediction_confidence +
        W_QUALITY * quality +
        W_CLASS * class_score +
        W_STABILITY * stability
    )

    cara_scores.append(cara)


cara_scores = np.array(cara_scores)


# ============================================================
# VALIDATION ACCURACY
# ============================================================

validation_accuracy = np.mean(
    all_predictions == y_val
)

print("\n==========================================")
print("CARA THRESHOLD SELECTION")
print("==========================================")

print(
    f"Validation Accuracy: "
    f"{validation_accuracy:.4f}"
)

print(
    f"Average Softmax Confidence: "
    f"{np.mean(all_confidences):.4f}"
)

print(
    f"Average CARA Score: "
    f"{np.mean(cara_scores):.4f}"
)


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

print("\n------------------------------------------")
print("CARA THRESHOLD ANALYSIS")
print("------------------------------------------")

print(
    "Threshold   Reliable   Unreliable   "
    "Coverage %   Reliable Accuracy"
)

best_threshold = None
best_accuracy = -1
best_coverage = 0

for threshold in THRESHOLDS:

    reliable = (
        cara_scores >= threshold
    )

    reliable_count = np.sum(reliable)
    unreliable_count = len(
        cara_scores
    ) - reliable_count

    coverage = (
        reliable_count /
        len(cara_scores)
    )

    if reliable_count > 0:

        reliable_accuracy = np.mean(
            all_predictions[reliable]
            == y_val[reliable]
        )

    else:

        reliable_accuracy = 0.0

    print(
        f"{threshold:<10.2f}"
        f"{reliable_count:<11}"
        f"{unreliable_count:<13}"
        f"{coverage * 100:<13.2f}"
        f"{reliable_accuracy:.4f}"
    )

    # --------------------------------------------------------
    # Selection criterion:
    # Highest reliable accuracy
    # with at least 50% validation coverage
    # --------------------------------------------------------

    if (
        coverage >= MIN_COVERAGE
        and
        reliable_accuracy > best_accuracy
    ):

        best_accuracy = (
            reliable_accuracy
        )

        best_threshold = threshold

        best_coverage = coverage


# ============================================================
# RESULT
# ============================================================

print("\n==========================================")
print("SELECTED CARA THRESHOLD")
print("==========================================")

print(
    f"Selected CARA Threshold : "
    f"{best_threshold:.2f}"
)

print(
    f"Reliable Predictions : "
    f"{int(best_coverage * len(cara_scores))}"
)

print(
    f"Reliable Percentage : "
    f"{best_coverage * 100:.2f}%"
)

print(
    f"Accuracy of Reliable Predictions : "
    f"{best_accuracy:.4f}"
)

print("\nSelection Criterion:")
print(
    "Highest reliable-prediction accuracy "
    "among thresholds with at least 50% "
    "validation coverage."
)


# ============================================================
# SAVE THRESHOLD
# ============================================================

os.makedirs(
    "dataset/processed/cara",
    exist_ok=True
)

threshold_path = (
    "dataset/processed/cara/"
    "cara_threshold.npy"
)

np.save(
    threshold_path,
    np.array(best_threshold)
)

print(
    f"\nCARA threshold saved to:"
)

print(threshold_path)

print("\n==========================================")
print("THRESHOLD SELECTION COMPLETE")
print("==========================================")