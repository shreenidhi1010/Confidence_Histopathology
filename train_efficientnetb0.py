import os
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from torchvision.models import efficientnet_b0
from torchvision.models import EfficientNet_B0_Weights

import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import accuracy_score


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)


# ============================================================
# LOAD DATASET
# ============================================================

X_train = np.load(
    "dataset/processed/X_train.npy"
)

X_val = np.load(
    "dataset/processed/X_val.npy"
)

y_train = np.load(
    "dataset/processed/y_train.npy"
)

y_val = np.load(
    "dataset/processed/y_val.npy"
)

num_classes = len(
    np.unique(y_train)
)

print("Training Images:", len(X_train))
print("Validation Images:", len(X_val))
print("Number of Classes:", num_classes)


# ============================================================
# DATASET CLASS
# ============================================================

class PanNukeDataset(Dataset):

    def __init__(
        self,
        images,
        labels
    ):

        self.images = images
        self.labels = labels


    def __len__(self):

        return len(self.images)


    def __getitem__(
        self,
        index
    ):

        image = self.images[index]

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        # HWC → CHW
        image = image.permute(
            2,
            0,
            1
        )

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return image, label


# ============================================================
# DATA LOADERS
# ============================================================

train_dataset = PanNukeDataset(
    X_train,
    y_train
)

val_dataset = PanNukeDataset(
    X_val,
    y_val
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


# ============================================================
# LOAD EFFICIENTNET-B0
# ============================================================

print()
print(
    "Loading EfficientNet-B0..."
)

model = efficientnet_b0(
    weights=EfficientNet_B0_Weights.DEFAULT
)


# Replace classifier

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model = model.to(device)

print(
    "EfficientNet-B0 Loaded Successfully!"
)


# ============================================================
# LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001
)


# ============================================================
# TRAINING
# ============================================================

epochs = 5

print()
print(
    "Starting EfficientNet-B0 training..."
)

print(
    "=========================================="
)


for epoch in range(epochs):

    model.train()

    running_loss = 0.0


    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)


        # Clear gradients

        optimizer.zero_grad()


        # Forward pass

        outputs = model(
            images
        )


        # Calculate loss

        loss = criterion(
            outputs,
            labels
        )


        # Backpropagation

        loss.backward()


        # Update weights

        optimizer.step()


        running_loss += (
            loss.item()
        )


    average_loss = (
        running_loss /
        len(train_loader)
    )


    print()
    print(
        f"Epoch {epoch + 1}/{epochs}"
    )

    print(
        "Training Loss:",
        average_loss
    )


# ============================================================
# VALIDATION
# ============================================================

print()
print(
    "=========================================="
)

print(
    "VALIDATION"
)

print(
    "=========================================="
)


model.eval()

predictions = []

true_labels = []


with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)


        outputs = model(
            images
        )


        _, preds = torch.max(
            outputs,
            1
        )


        predictions.extend(
            preds.cpu().numpy()
        )

        true_labels.extend(
            labels.numpy()
        )


validation_accuracy = accuracy_score(
    true_labels,
    predictions
)


print()
print(
    "Validation Accuracy:",
    validation_accuracy
)


# ============================================================
# SAVE MODEL
# ============================================================

os.makedirs(
    "models",
    exist_ok=True
)


MODEL_PATH = (
    "models/efficientnetb0.pth"
)


torch.save(
    model.state_dict(),
    MODEL_PATH
)


print()
print(
    "=========================================="
)

print(
    "EfficientNet-B0 Model Saved!"
)

print(
    "Path:",
    MODEL_PATH
)

print(
    "=========================================="
)