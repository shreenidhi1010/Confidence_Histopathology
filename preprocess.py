import zipfile
import os

zip_files = [
    ("dataset/fold_1.zip", "dataset/Fold1"),
    ("dataset/fold_2.zip", "dataset/Fold2"),
    ("dataset/fold_3.zip", "dataset/Fold3")
]

for zip_path, extract_path in zip_files:

    os.makedirs(extract_path, exist_ok=True)

    print(f"Extracting {zip_path}...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_path)

print("\n✅ All PanNuke folds extracted successfully!")