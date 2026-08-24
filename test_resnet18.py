import numpy as np
import torch

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from torchvision.models import resnet18
from torchvision.models import ResNet18_Weights

import torch.nn as nn
from sklearn.metrics import accuracy_score

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)

# -----------------------------
# Load Test Dataset
# -----------------------------
X_test = np.load("dataset/processed/X_test.npy")
y_test = np.load("dataset/processed/y_test.npy")

num_classes = len(np.unique(y_test))

print("Total Test Images:", len(X_test))

# -----------------------------
# Dataset Class
# -----------------------------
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

# -----------------------------
# Load Model
# -----------------------------
model = resnet18(weights=ResNet18_Weights.DEFAULT)

model.fc = nn.Linear(
    model.fc.in_features,
    num_classes
)

model.load_state_dict(torch.load("models/resnet18.pth", map_location=device))

model = model.to(device)

model.eval()

print("\nResNet18 Model Loaded Successfully!")

# -----------------------------
# Prediction
# -----------------------------
predictions = []
true_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, preds = torch.max(outputs,1)

        predictions.extend(preds.cpu().numpy())

        true_labels.extend(labels.numpy())

# -----------------------------
# Accuracy
# -----------------------------
accuracy = accuracy_score(true_labels, predictions)

print("\nTest Accuracy:", accuracy)

# -----------------------------
# Display Sample Predictions
# -----------------------------
print("\nSample Predictions\n")

for i in range(10):

    print("--------------------------------")

    print("Image :", i+1)

    print("Actual Label    :", true_labels[i])

    print("Predicted Label :", predictions[i])

print("--------------------------------")