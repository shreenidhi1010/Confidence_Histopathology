import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18

from sklearn.metrics import accuracy_score


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using Device:", device)


# ============================================================
# LOAD PANNUKE VALIDATION DATA
# ============================================================

X_val = np.load("dataset/processed/X_val.npy")
y_val = np.load("dataset/processed/y_val.npy")

num_classes = len(np.unique(y_val))

print("Total Validation Images:", len(X_val))
print("Number of Classes:", num_classes)


# ============================================================
# DATASET
# ============================================================

class PanNukeDataset(Dataset):

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = self.images[index]

        image = torch.tensor(
            image
        ).permute(2, 0, 1).float()

        label = torch.tensor(
            self.labels[index]
        ).long()

        return image, label


val_dataset = PanNukeDataset(
    X_val,
    y_val
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


# ============================================================
# LOAD RESNET18
# ============================================================

model = resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    num_classes
)

model.load_state_dict(
    torch.load(
        "models/resnet18.pth",
        map_location=device
    )
)

model = model.to(device)

model.eval()

print("ResNet18 Model Loaded Successfully!")


# ============================================================
# GET SOFTMAX CONFIDENCE
# ============================================================

all_confidences = []
all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predictions = torch.max(
            probabilities,
            dim=1
        )

        all_confidences.extend(
            confidence.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


all_confidences = np.array(all_confidences)
all_predictions = np.array(all_predictions)
all_labels = np.array(all_labels)


# ============================================================
# VALIDATION ACCURACY
# ============================================================

validation_accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print()
print("==========================================")
print("SOFTMAX THRESHOLD SELECTION")
print("==========================================")

print(
    f"Validation Accuracy: "
    f"{validation_accuracy:.4f}"
)

print(
    f"Average Softmax Confidence: "
    f"{all_confidences.mean():.4f}"
)


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

thresholds = np.arange(
    0.50,
    0.96,
    0.05
)

results = []


print()
print("------------------------------------------")
print("THRESHOLD ANALYSIS")
print("------------------------------------------")

print(
    f"{'Threshold':<12}"
    f"{'Reliable':<12}"
    f"{'Unreliable':<14}"
    f"{'Reliable %':<14}"
    f"{'Reliable Accuracy':<18}"
)


for threshold in thresholds:

    reliable_mask = (
        all_confidences >= threshold
    )

    reliable_count = reliable_mask.sum()

    unreliable_count = (
        len(all_confidences)
        - reliable_count
    )

    reliable_percentage = (
        reliable_count
        / len(all_confidences)
        * 100
    )

    # Accuracy among predictions classified
    # as reliable
    if reliable_count > 0:

        reliable_accuracy = accuracy_score(
            all_labels[reliable_mask],
            all_predictions[reliable_mask]
        )

    else:

        reliable_accuracy = 0


    results.append(
        (
            threshold,
            reliable_count,
            unreliable_count,
            reliable_percentage,
            reliable_accuracy
        )
    )


    print(
        f"{threshold:<12.2f}"
        f"{reliable_count:<12}"
        f"{unreliable_count:<14}"
        f"{reliable_percentage:<14.2f}"
        f"{reliable_accuracy:<18.4f}"
    )


# ============================================================
# SELECT THRESHOLD
# ============================================================

# We want the highest reliable accuracy
# while still retaining a reasonable number
# of predictions.

minimum_coverage = 0.50

valid_results = [
    r for r in results
    if r[3] / 100 >= minimum_coverage
]


best_result = max(
    valid_results,
    key=lambda x: x[4]
)

best_threshold = best_result[0]


# ============================================================
# FINAL RESULT
# ============================================================

print()
print("==========================================")
print("SELECTED SOFTMAX THRESHOLD")
print("==========================================")

print(
    f"Selected Threshold : "
    f"{best_threshold:.2f}"
)

print(
    f"Reliable Predictions : "
    f"{best_result[1]}"
)

print(
    f"Reliable Percentage : "
    f"{best_result[3]:.2f}%"
)

print(
    f"Accuracy of Reliable Predictions : "
    f"{best_result[4]:.4f}"
)

print()
print("Selection Criterion:")
print(
    "Highest accuracy among reliable predictions "
    "with at least 50% validation coverage."
)


# ============================================================
# SAVE THRESHOLD
# ============================================================

np.save(
    "dataset/processed/softmax_threshold.npy",
    np.array(best_threshold)
)

print()
print(
    "Threshold saved to:"
)

print(
    "dataset/processed/softmax_threshold.npy"
)