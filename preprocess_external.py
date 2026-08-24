import os
import numpy as np
from PIL import Image

# ---------------------------------------
# Paths
# ---------------------------------------

INPUT_DIR = "dataset/external/CRC-VAL-HE-7K"
OUTPUT_DIR = "dataset/external/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------
# Settings
# ---------------------------------------

IMAGE_SIZE = 256

# Use all images
MAX_IMAGES = None

images = []
labels = []
class_names = []

# ---------------------------------------
# Find class folders
# ---------------------------------------

folders = sorted([
    folder
    for folder in os.listdir(INPUT_DIR)
    if os.path.isdir(
        os.path.join(INPUT_DIR, folder)
    )
])

print("External Dataset Classes:")
print(folders)

# ---------------------------------------
# Process Images
# ---------------------------------------

image_count = 0

for label, folder in enumerate(folders):

    folder_path = os.path.join(
        INPUT_DIR,
        folder
    )

    class_names.append(folder)

    files = sorted(os.listdir(folder_path))

    print(
        f"\nProcessing {folder}..."
    )

    class_count = 0

    for filename in files:

        if MAX_IMAGES is not None:
            if image_count >= MAX_IMAGES:
                break

        if not filename.lower().endswith(
            (".png", ".jpg", ".jpeg", ".tif", ".tiff")
        ):
            continue

        image_path = os.path.join(
            folder_path,
            filename
        )

        try:

            # Load image
            image = Image.open(
                image_path
            ).convert("RGB")

            # Resize to model input size
            image = image.resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            # Convert to NumPy
            image = np.array(image)

            # Normalize
            image = image.astype(
                np.float32
            ) / 255.0

            images.append(image)
            labels.append(label)

            image_count += 1
            class_count += 1

        except Exception as e:

            print(
                "Error:",
                image_path,
                e
            )

    print(
        f"{folder} images processed: {class_count}"
    )


# ---------------------------------------
# Convert to NumPy arrays
# ---------------------------------------

images = np.array(images)
labels = np.array(labels)


# ---------------------------------------
# Save processed data
# ---------------------------------------

np.save(
    os.path.join(
        OUTPUT_DIR,
        "X_external.npy"
    ),
    images
)

np.save(
    os.path.join(
        OUTPUT_DIR,
        "y_external.npy"
    ),
    labels
)

np.save(
    os.path.join(
        OUTPUT_DIR,
        "class_names.npy"
    ),
    np.array(class_names)
)


# ---------------------------------------
# Final Information
# ---------------------------------------

print("\n================================")
print("EXTERNAL DATASET PREPARED")
print("================================")

print(
    "Total Images :",
    len(images)
)

print(
    "Image Shape  :",
    images.shape
)

print(
    "Labels Shape :",
    labels.shape
)

print("\nClasses:")

for i, name in enumerate(class_names):

    count = np.sum(labels == i)

    print(
        f"{i} : {name} -> {count} images"
    )

print(
    "\nExternal Dataset Saved Successfully!"
)