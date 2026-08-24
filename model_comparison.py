import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from torchvision.models import (
    resnet18,
    ResNet18_Weights,
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights,
    efficientnet_b0,
    EfficientNet_B0_Weights
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import matplotlib.pyplot as plt

# ---------------------------------------
# Device
# ---------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using Device :", device)

# ---------------------------------------
# Load Dataset
# ---------------------------------------

X_test = np.load("dataset/processed/X_test.npy")
y_test = np.load("dataset/processed/y_test.npy")

num_classes = len(np.unique(y_test))

# ---------------------------------------
# Dataset
# ---------------------------------------

class PanNukeDataset(Dataset):

    def __init__(self, images, labels):

        self.images = images
        self.labels = labels

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        image = torch.tensor(
            self.images[index]
        ).permute(2,0,1).float()

        label = torch.tensor(
            self.labels[index]
        ).long()

        return image,label


test_dataset = PanNukeDataset(
    X_test,
    y_test
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# ---------------------------------------
# Evaluation Function
# ---------------------------------------

def evaluate(model):

    model.eval()

    predictions = []
    labels_all = []

    confidences = []

    with torch.no_grad():

        for images,labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            probs = F.softmax(outputs,dim=1)

            conf,preds = torch.max(
                probs,
                1
            )

            predictions.extend(
                preds.cpu().numpy()
            )

            labels_all.extend(
                labels.numpy()
            )

            confidences.extend(
                conf.cpu().numpy()
            )

    accuracy = accuracy_score(
        labels_all,
        predictions
    )

    precision = precision_score(
        labels_all,
        predictions,
        average="weighted"
    )

    recall = recall_score(
        labels_all,
        predictions,
        average="weighted"
    )

    f1 = f1_score(
        labels_all,
        predictions,
        average="weighted"
    )

    avg_confidence = np.mean(confidences)

    reliability = np.sum(
        np.array(confidences)>=0.80
    )/len(confidences)

    return accuracy,precision,recall,f1,avg_confidence,reliability

# ---------------------------------------
# ResNet18
# ---------------------------------------

resnet = resnet18(
    weights=ResNet18_Weights.DEFAULT
)

resnet.fc = nn.Linear(
    resnet.fc.in_features,
    num_classes
)

resnet.load_state_dict(
    torch.load(
        "models/resnet18.pth",
        map_location=device
    )
)

resnet.to(device)

# ---------------------------------------
# MobileNetV3
# ---------------------------------------

mobilenet = mobilenet_v3_small(
    weights=MobileNet_V3_Small_Weights.DEFAULT
)

mobilenet.classifier[3] = nn.Linear(
    mobilenet.classifier[3].in_features,
    num_classes
)

mobilenet.load_state_dict(
    torch.load(
        "models/mobilenetv3.pth",
        map_location=device
    )
)

mobilenet.to(device)

# ---------------------------------------
# EfficientNet
# ---------------------------------------

efficient = efficientnet_b0(
    weights=EfficientNet_B0_Weights.DEFAULT
)

efficient.classifier[1] = nn.Linear(
    efficient.classifier[1].in_features,
    num_classes
)

efficient.load_state_dict(
    torch.load(
        "models/efficientnet_b0.pth",
        map_location=device
    )
)

efficient.to(device)

# ---------------------------------------
# Evaluate
# ---------------------------------------

results = {}

results["ResNet18"] = evaluate(resnet)

results["MobileNetV3"] = evaluate(mobilenet)

results["EfficientNet-B0"] = evaluate(efficient)

# ---------------------------------------
# Print
# ---------------------------------------

print("\nMODEL COMPARISON\n")

print("{:<18}{:<10}{:<10}{:<10}{:<10}{:<12}{:<12}".format(
    "Model",
    "Acc",
    "Prec",
    "Recall",
    "F1",
    "Confidence",
    "Reliable%"
))

for model,data in results.items():

    print("{:<18}{:<10.4f}{:<10.4f}{:<10.4f}{:<10.4f}{:<12.4f}{:<12.2f}".format(

        model,
        data[0],
        data[1],
        data[2],
        data[3],
        data[4],
        data[5]*100

    ))

# ---------------------------------------
# Accuracy Chart
# ---------------------------------------

models = list(results.keys())

accuracy = [results[m][0] for m in models]

plt.figure(figsize=(7,5))

plt.bar(models,accuracy)

plt.ylabel("Accuracy")

plt.title("Model Comparison")

plt.savefig(
    "outputs/model_accuracy.png",
    dpi=300
)

plt.show()

print("\nComparison Completed Successfully!")