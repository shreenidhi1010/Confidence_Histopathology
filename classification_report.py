import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ------------------------------------
# Device
# ------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)

# ------------------------------------
# Load Dataset
# ------------------------------------
X_test = np.load("dataset/processed/X_test.npy")
y_test = np.load("dataset/processed/y_test.npy")

num_classes = len(np.unique(y_test))

# ------------------------------------
# Dataset Class
# ------------------------------------
class PanNukeDataset(Dataset):

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = torch.tensor(self.images[index]).permute(2,0,1).float()
        label = torch.tensor(self.labels[index]).long()

        return image, label

test_dataset = PanNukeDataset(X_test, y_test)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# ------------------------------------
# Load Model
# ------------------------------------
model = resnet18(weights=ResNet18_Weights.DEFAULT)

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

model.to(device)
model.eval()

print("Model Loaded Successfully!")

# ------------------------------------
# Prediction
# ------------------------------------
predictions = []
true_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, preds = torch.max(outputs,1)

        predictions.extend(preds.cpu().numpy())

        true_labels.extend(labels.numpy())

# ------------------------------------
# Metrics
# ------------------------------------
accuracy = accuracy_score(true_labels, predictions)

precision = precision_score(
    true_labels,
    predictions,
    average="weighted"
)

recall = recall_score(
    true_labels,
    predictions,
    average="weighted"
)

f1 = f1_score(
    true_labels,
    predictions,
    average="weighted"
)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

# ------------------------------------
# Class Names
# ------------------------------------
class_names = [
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
]

# ------------------------------------
# Classification Report
# ------------------------------------
report = classification_report(
    true_labels,
    predictions,
    target_names=class_names,
    digits=4
)

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================\n")

print(report)

# ------------------------------------
# Save Report
# ------------------------------------
with open("outputs/classification_report.txt","w") as f:

    f.write("=============================\n")
    f.write("MODEL PERFORMANCE\n")
    f.write("=============================\n\n")

    f.write(f"Accuracy  : {accuracy:.4f}\n")
    f.write(f"Precision : {precision:.4f}\n")
    f.write(f"Recall    : {recall:.4f}\n")
    f.write(f"F1 Score  : {f1:.4f}\n\n")

    f.write(report)

print("\nClassification Report Saved Successfully!")