import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
import torch.nn as nn
import torch.nn.functional as F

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
    batch_size=1,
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

model.load_state_dict(
    torch.load("models/resnet18.pth", map_location=device)
)

model = model.to(device)
model.eval()

print("\nModel Loaded Successfully!\n")

# -----------------------------
# Confidence Estimation
# -----------------------------
confidence_scores = []

with torch.no_grad():

    for i, (image, label) in enumerate(test_loader):

        image = image.to(device)

        outputs = model(image)

        probabilities = F.softmax(outputs, dim=1)

        confidence, prediction = torch.max(probabilities, 1)

        confidence_scores.append(confidence.item())

        if i < 10:

            print("--------------------------------------")
            print("Image :", i+1)
            print("Actual Label     :", label.item())
            print("Predicted Label  :", prediction.item())
            print("Confidence Score :", round(confidence.item(),4))

print("\n--------------------------------------")
print("Average Confidence :", round(np.mean(confidence_scores),4))

np.save("outputs/confidence_scores.npy", confidence_scores)

print("\nConfidence Scores Saved Successfully!")