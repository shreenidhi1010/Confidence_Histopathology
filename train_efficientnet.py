import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from torchvision.models import efficientnet_b0
from torchvision.models import EfficientNet_B0_Weights

import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import accuracy_score
import os


# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)


# -----------------------------
# Load Dataset
# -----------------------------
X_train = np.load("dataset/processed/X_train.npy")
X_val = np.load("dataset/processed/X_val.npy")

y_train = np.load("dataset/processed/y_train.npy")
y_val = np.load("dataset/processed/y_val.npy")

num_classes = len(np.unique(y_train))


# -----------------------------
# Dataset
# -----------------------------
class PanNukeDataset(Dataset):

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = torch.tensor(self.images[index]).permute(2, 0, 1).float()
        label = torch.tensor(self.labels[index]).long()

        return image, label


train_dataset = PanNukeDataset(X_train, y_train)
val_dataset = PanNukeDataset(X_val, y_val)

train_loader = DataLoader(train_dataset,
                          batch_size=32,
                          shuffle=True)

val_loader = DataLoader(val_dataset,
                        batch_size=32,
                        shuffle=False)


# -----------------------------
# EfficientNet-B0
# -----------------------------
model = efficientnet_b0(
    weights=EfficientNet_B0_Weights.DEFAULT
)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model = model.to(device)


# -----------------------------
# Loss
# -----------------------------
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001
)


# -----------------------------
# Training
# -----------------------------
epochs = 5

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(f"\nEpoch {epoch+1}/{epochs}")
    print("Training Loss:", running_loss / len(train_loader))


# -----------------------------
# Validation
# -----------------------------
model.eval()

predictions = []
true_labels = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        _, preds = torch.max(outputs, 1)

        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.numpy())


accuracy = accuracy_score(
    true_labels,
    predictions
)

print("\nValidation Accuracy:", accuracy)


# -----------------------------
# Save Model
# -----------------------------
os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/efficientnet_b0.pth"
)

print("\n✅ EfficientNet-B0 Model Saved")