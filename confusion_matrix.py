import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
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
# Confusion Matrix
# ------------------------------------
cm = confusion_matrix(
    true_labels,
    predictions
)

# ------------------------------------
# Plot
# ------------------------------------
plt.figure(figsize=(12,10))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Confusion Matrix - ResNet18")

plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion Matrix Saved Successfully!")