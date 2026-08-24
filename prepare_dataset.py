import numpy as np
import os

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


# -----------------------------
# Load One Fold
# -----------------------------
def load_fold(fold_number):

    base_path = f"dataset/Fold{fold_number}/Fold {fold_number}"

    images = np.load(
        os.path.join(
            base_path,
            "images",
            f"fold{fold_number}",
            "images.npy"
        )
    )

    labels = np.load(
        os.path.join(
            base_path,
            "images",
            f"fold{fold_number}",
            "types.npy"
        ),
        allow_pickle=True
    )

    return images, labels


# -----------------------------
# Load all three folds
# -----------------------------
images1, labels1 = load_fold(1)
images2, labels2 = load_fold(2)
images3, labels3 = load_fold(3)

print("Fold1 :", images1.shape)
print("Fold2 :", images2.shape)
print("Fold3 :", images3.shape)


# -----------------------------
# Combine all folds
# -----------------------------
images = np.concatenate(
    [images1, images2, images3],
    axis=0
)

labels = np.concatenate(
    [labels1, labels2, labels3],
    axis=0
)

print("\nTotal Images :", len(images))


# -----------------------------
# Normalize Images
# -----------------------------
images = images.astype(np.float32)

images = images / 255.0


# -----------------------------
# Encode Labels
# -----------------------------
encoder = LabelEncoder()

labels = encoder.fit_transform(labels)

print("\nNumber of Classes :", len(encoder.classes_))

print("\nClasses")

for i, name in enumerate(encoder.classes_):
    print(i, "->", name)


# -----------------------------
# Split Dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(

    images,
    labels,

    test_size=0.20,

    random_state=42,

    stratify=labels

)


X_train, X_val, y_train, y_val = train_test_split(

    X_train,
    y_train,

    test_size=0.10,

    random_state=42,

    stratify=y_train

)


print("\nTraining :", X_train.shape)

print("Validation :", X_val.shape)

print("Testing :", X_test.shape)


# -----------------------------
# Save Dataset
# -----------------------------
os.makedirs("dataset/processed", exist_ok=True)

np.save("dataset/processed/X_train.npy", X_train)
np.save("dataset/processed/X_val.npy", X_val)
np.save("dataset/processed/X_test.npy", X_test)

np.save("dataset/processed/y_train.npy", y_train)
np.save("dataset/processed/y_val.npy", y_val)
np.save("dataset/processed/y_test.npy", y_test)

np.save(
    "dataset/processed/class_names.npy",
    encoder.classes_
)

print("\n✅ Dataset Prepared Successfully")