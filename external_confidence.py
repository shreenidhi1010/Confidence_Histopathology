import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18

# ---------------------------------------
# Device
# ---------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)


# ---------------------------------------
# Load External Dataset
# ---------------------------------------

X_external = np.load(
    "dataset/external/processed/X_external.npy"
)

y_external = np.load(
    "dataset/external/processed/y_external.npy"
)

class_names = np.load(
    "dataset/external/processed/class_names.npy"
)

print("Total External Images:", len(X_external))


# ---------------------------------------
# Dataset Class
# ---------------------------------------

class ExternalDataset(Dataset):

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


dataset = ExternalDataset(
    X_external,
    y_external
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False
)


# ---------------------------------------
# Load ResNet18
# ---------------------------------------

# IMPORTANT:
# Your PanNuke model has 19 output classes.

model = resnet18(
    weights=None
)

model.fc = nn.Linear(
    model.fc.in_features,
    19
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


# ---------------------------------------
# Confidence Prediction
# ---------------------------------------

all_predictions = []
all_confidences = []
all_true_labels = []


with torch.no_grad():

    for images, labels in loader:

        images = images.to(device)

        outputs = model(images)

        # Convert logits to probabilities
        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        # Maximum probability
        confidence, predictions = torch.max(
            probabilities,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_confidences.extend(
            confidence.cpu().numpy()
        )

        all_true_labels.extend(
            labels.numpy()
        )


# ---------------------------------------
# Convert to NumPy
# ---------------------------------------

all_predictions = np.array(
    all_predictions
)

all_confidences = np.array(
    all_confidences
)

all_true_labels = np.array(
    all_true_labels
)


# ---------------------------------------
# Display Sample Predictions
# ---------------------------------------

print("\n")
print("======================================")
print("EXTERNAL DATASET CONFIDENCE ANALYSIS")
print("======================================")

for i in range(
    min(10, len(X_external))
):

    predicted_class = (
        all_predictions[i]
    )

    print("\n--------------------------------------")

    print(
        "Image :",
        i + 1
    )

    print(
        "Actual External Label :",
        class_names[
            all_true_labels[i]
        ]
    )

    # The model's 19-class output is a
    # PanNuke class index.
    print(
        "Predicted PanNuke Label :",
        predicted_class
    )

    print(
        "Confidence Score :",
        round(
            float(
                all_confidences[i]
            ),
            4
        )
    )


# ---------------------------------------
# Average Confidence
# ---------------------------------------

average_confidence = np.mean(
    all_confidences
)

print("\n--------------------------------------")

print(
    "Average External Confidence :",
    round(
        float(average_confidence),
        4
    )
)


# ---------------------------------------
# Save Results
# ---------------------------------------

results = np.column_stack(
    (
        np.arange(
            1,
            len(X_external) + 1
        ),

        all_true_labels,

        all_predictions,

        all_confidences
    )
)

np.savetxt(
    "dataset/external/processed/"
    "external_confidence_results.csv",

    results,

    delimiter=",",

    header=(
        "Image,"
        "External_Label,"
        "Predicted_PanNuke_Label,"
        "Confidence"
    ),

    comments=""
)


print(
    "\nExternal Confidence Results "
    "Saved Successfully!"
)