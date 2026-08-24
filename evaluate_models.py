import os
import numpy as np
import torch
import torch.nn as nn

from torchvision.models import (
    resnet18,
    mobilenet_v3_small
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# CONFIGURATION
# ============================================================

TEST_X_PATH = "dataset/processed/X_test.npy"
TEST_Y_PATH = "dataset/processed/y_test.npy"

RESNET_PATH = "models/resnet18.pth"
MOBILENET_PATH = "models/mobilenetv3.pth"

OUTPUT_DIR = "dataset/processed/evaluation"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using Device:", device)


# ============================================================
# LOAD TEST DATA
# ============================================================

X_test = np.load(
    TEST_X_PATH
)

y_test = np.load(
    TEST_Y_PATH
)

NUM_CLASSES = len(
    np.unique(y_test)
)

print(
    "Total Test Images:",
    len(X_test)
)

print(
    "Number of Classes:",
    NUM_CLASSES
)


# ============================================================
# PREPARE IMAGES
#
# MUST MATCH TRAINING
# ============================================================

def prepare_batch(images):

    tensors = []

    for image in images:

        image = np.asarray(
            image
        ).astype(
            np.float32
        )

        if image.ndim == 3:

            if image.shape[-1] == 3:

                image = np.transpose(
                    image,
                    (2, 0, 1)
                )

        tensor = torch.tensor(
            image,
            dtype=torch.float32
        )

        tensors.append(
            tensor
        )

    batch = torch.stack(
        tensors,
        dim=0
    )

    return batch.to(
        device
    )


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(
    model,
    model_name
):

    model.eval()

    predictions = []

    batch_size = 32

    with torch.no_grad():

        for start in range(
            0,
            len(X_test),
            batch_size
        ):

            batch = X_test[
                start:
                start + batch_size
            ]

            images = prepare_batch(
                batch
            )

            outputs = model(
                images
            )

            _, preds = torch.max(
                outputs,
                dim=1
            )

            predictions.extend(
                preds.cpu().numpy()
            )

    predictions = np.array(
        predictions
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    print()
    print(
        "============================================================"
    )

    print(
        model_name
    )

    print(
        "============================================================"
    )

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1-score : {f1:.4f}"
    )

    print()
    print(
        "Classification Report:"
    )

    print(
        report
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            model_name.lower() +
            "_confusion_matrix.npy"
        ),
        cm
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Predictions": predictions
    }


# ============================================================
# RESNET18
# ============================================================

print()
print(
    "Loading ResNet18..."
)

resnet = resnet18(
    weights=None
)

resnet.fc = nn.Linear(
    resnet.fc.in_features,
    NUM_CLASSES
)

resnet_checkpoint = torch.load(
    RESNET_PATH,
    map_location=device
)

resnet.load_state_dict(
    resnet_checkpoint
)

resnet = resnet.to(
    device
)

print(
    "ResNet18 Loaded Successfully!"
)


resnet_results = evaluate_model(
    resnet,
    "ResNet18"
)


# ============================================================
# MOBILENETV3
# ============================================================

print()
print(
    "Loading MobileNetV3..."
)

mobilenet = mobilenet_v3_small(
    weights=None
)

mobilenet.classifier[3] = nn.Linear(
    mobilenet.classifier[3].in_features,
    NUM_CLASSES
)

mobilenet_checkpoint = torch.load(
    MOBILENET_PATH,
    map_location=device
)

mobilenet.load_state_dict(
    mobilenet_checkpoint
)

mobilenet = mobilenet.to(
    device
)

print(
    "MobileNetV3 Loaded Successfully!"
)


mobilenet_results = evaluate_model(
    mobilenet,
    "MobileNetV3"
)


# ============================================================
# COMPARISON TABLE
# ============================================================

comparison = [

    {
        "Model":
            resnet_results["Model"],

        "Accuracy":
            resnet_results["Accuracy"],

        "Precision":
            resnet_results["Precision"],

        "Recall":
            resnet_results["Recall"],

        "F1_Score":
            resnet_results["F1_Score"]
    },

    {
        "Model":
            mobilenet_results["Model"],

        "Accuracy":
            mobilenet_results["Accuracy"],

        "Precision":
            mobilenet_results["Precision"],

        "Recall":
            mobilenet_results["Recall"],

        "F1_Score":
            mobilenet_results["F1_Score"]
    }

]


import pandas as pd

comparison_df = pd.DataFrame(
    comparison
)

comparison_file = os.path.join(
    OUTPUT_DIR,
    "model_comparison.csv"
)

comparison_df.to_csv(
    comparison_file,
    index=False
)


# ============================================================
# PRINT FINAL COMPARISON
# ============================================================

print()
print(
    "============================================================"
)

print(
    "FINAL MODEL COMPARISON"
)

print(
    "============================================================"
)

print(
    comparison_df.to_string(
        index=False
    )
)

print()
print(
    "Results saved to:"
)

print(
    comparison_file
)

print()
print(
    "Model evaluation complete."
)