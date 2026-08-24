import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

import matplotlib.pyplot as plt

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
# Prediction Probabilities
# ------------------------------------
probabilities = []
true_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probs = F.softmax(outputs, dim=1)

        probabilities.extend(probs.cpu().numpy())

        true_labels.extend(labels.numpy())

probabilities = np.array(probabilities)
true_labels = np.array(true_labels)

# ------------------------------------
# One-vs-Rest ROC
# ------------------------------------
y_true = label_binarize(true_labels, classes=np.arange(num_classes))

plt.figure(figsize=(10,8))

for i in range(num_classes):

    fpr, tpr, _ = roc_curve(
        y_true[:, i],
        probabilities[:, i]
    )

    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"Class {i} (AUC={roc_auc:.2f})"
    )

plt.plot([0,1],[0,1],'k--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Multi-Class ROC Curve (ResNet18)")
plt.legend(fontsize=7, loc="lower right")

plt.savefig(
    "outputs/roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nROC Curve Saved Successfully!")