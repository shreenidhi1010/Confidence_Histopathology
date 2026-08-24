import os

train_images = "dataset/PanNuke/train/images"
train_masks = "dataset/PanNuke/train/masks"

print("=" * 40)
print("Training Dataset Information")
print("=" * 40)

print("Total Images :", len(os.listdir(train_images)))
print("Total Masks  :", len(os.listdir(train_masks)))

print("\nSample Image Files:")
for file in sorted(os.listdir(train_images))[:5]:
    print(file)

print("\nSample Mask Files:")
for file in sorted(os.listdir(train_masks))[:5]:
    print(file)