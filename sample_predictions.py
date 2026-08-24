import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet18, ResNet18_Weights
import matplotlib.pyplot as plt

# --------------------------------
# Device
# --------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)

# --------------------------------
# Load Test Dataset
# --------------------------------
X_test = np.load("dataset/processed/X_test.npy")
y_test = np.load("dataset/processed/y_test.npy")

print("Minimum Pixel Value :", X_test.min())
print("Maximum Pixel Value :", X_test.max())

num_classes = len(np.unique(y_test))

# --------------------------------
# Tissue Class Names
# --------------------------------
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

# --------------------------------
# Load Trained ResNet18 Model
# --------------------------------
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

print("\nResNet18 Model Loaded Successfully!")

# --------------------------------
# Confidence Threshold
# --------------------------------
threshold = 0.80

# --------------------------------
# Display Sample Predictions
# --------------------------------
plt.figure(figsize=(15, 15))

for i in range(9):

    image_tensor = torch.tensor(
        X_test[i]
    ).permute(2, 0, 1).float().unsqueeze(0)

    image_tensor = image_tensor.to(device)

    with torch.no_grad():

        output = model(image_tensor)

        probability = F.softmax(output, dim=1)

        confidence, prediction = torch.max(
            probability,
            1
        )

    confidence = confidence.item()
    prediction = prediction.item()

    status = (
        "Reliable"
        if confidence >= threshold
        else "Unreliable"
    )

    # ----------------------------
    # Prepare image for display
    # ----------------------------
    image = X_test[i].copy()

    # Convert normalized image back to RGB
    if image.max() <= 1.0:
        image = image * 255

    image = image.astype(np.uint8)

    plt.subplot(3, 3, i + 1)

    plt.imshow(image)

    plt.axis("off")

    plt.title(
        f"Actual : {class_names[y_test[i]]}\n"
        f"Predicted : {class_names[prediction]}\n"
        f"Confidence : {confidence:.2f}\n"
        f"Status : {status}",
        fontsize=9
    )

plt.tight_layout()

# --------------------------------
# Save Figure
# --------------------------------
plt.savefig(
    "outputs/sample_predictions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSample Predictions Saved Successfully!")