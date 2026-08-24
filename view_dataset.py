import os
import cv2
import matplotlib.pyplot as plt

image_folder = "dataset/PanNuke/train/images"
mask_folder = "dataset/PanNuke/train/masks"

image_name = sorted(os.listdir(image_folder))[0]
mask_name = sorted(os.listdir(mask_folder))[0]

image = cv2.imread(os.path.join(image_folder, image_name))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

mask = cv2.imread(os.path.join(mask_folder, mask_name), cv2.IMREAD_GRAYSCALE)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title(f"Image: {image_name}")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask, cmap="gray")
plt.title(f"Mask: {mask_name}")
plt.axis("off")

plt.tight_layout()
plt.show()