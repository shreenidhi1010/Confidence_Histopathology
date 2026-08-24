import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# --------------------------------------------------
# Paths
# --------------------------------------------------

IMAGE_DIR = "dataset/external/CRC-VAL-HE-7K"

CONFIDENCE_FILE = (
    "dataset/external/processed/"
    "external_confidence_results.csv"
)

OUTPUT_FILE = "external_sample_predictions.png"

THRESHOLD = 0.8


# --------------------------------------------------
# Load confidence results
# --------------------------------------------------

results = np.loadtxt(
    CONFIDENCE_FILE,
    delimiter=",",
    skiprows=1
)

# Columns:
# 0 = Image number
# 1 = Actual external label
# 2 = Predicted PanNuke label
# 3 = Confidence

confidences = results[:, 3]


# --------------------------------------------------
# Find all image files
# --------------------------------------------------

image_records = []

class_folders = sorted([
    folder
    for folder in os.listdir(IMAGE_DIR)
    if os.path.isdir(
        os.path.join(IMAGE_DIR, folder)
    )
])

for class_name in class_folders:

    folder_path = os.path.join(
        IMAGE_DIR,
        class_name
    )

    for filename in sorted(
        os.listdir(folder_path)
    ):

        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png", ".tif", ".tiff")
        ):

            image_records.append(
                (
                    class_name,
                    os.path.join(
                        folder_path,
                        filename
                    )
                )
            )


print(
    "Total original images found:",
    len(image_records)
)

print(
    "Total prediction results:",
    len(confidences)
)


# --------------------------------------------------
# Select representative images
# --------------------------------------------------

reliable_indices = np.where(
    confidences >= THRESHOLD
)[0]

unreliable_indices = np.where(
    confidences < THRESHOLD
)[0]


# Pick 2 reliable and 2 unreliable
selected_indices = []

if len(reliable_indices) >= 2:
    selected_indices.extend(
        reliable_indices[:2]
    )

if len(unreliable_indices) >= 2:
    selected_indices.extend(
        unreliable_indices[:2]
    )


# --------------------------------------------------
# Create figure
# --------------------------------------------------

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 11)
)

axes = axes.flatten()


# --------------------------------------------------
# Display selected images
# --------------------------------------------------

for plot_index, data_index in enumerate(
    selected_indices
):

    class_name, image_path = image_records[
        data_index
    ]

    confidence = confidences[
        data_index
    ]

    predicted_label = int(
        results[data_index, 2]
    )

    # Reliability
    if confidence >= THRESHOLD:
        status = "RELIABLE"
    else:
        status = "UNRELIABLE"

    # Load image
    image = Image.open(
        image_path
    ).convert("RGB")

    axes[plot_index].imshow(image)

    axes[plot_index].axis("off")

    axes[plot_index].set_title(
        f"Actual Class: {class_name}\n"
        f"Predicted PanNuke Label: {predicted_label}\n"
        f"Confidence: {confidence:.4f}\n"
        f"Threshold: {THRESHOLD}\n"
        f"Status: {status}",
        fontsize=11
    )


# --------------------------------------------------
# Overall title
# --------------------------------------------------

fig.suptitle(
    "External Dataset Sample Predictions\n"
    "CRC-VAL-HE-7K",
    fontsize=16
)

plt.tight_layout(
    rect=[0, 0, 1, 0.94]
)


# --------------------------------------------------
# Save figure
# --------------------------------------------------

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(
    "\nSample prediction figure saved as:"
)

print(
    OUTPUT_FILE
)