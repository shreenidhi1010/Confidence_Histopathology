import numpy as np
import matplotlib.pyplot as plt

images = np.load("dataset/Fold1/Fold 1/images/fold1/images.npy")
types = np.load("dataset/Fold1/Fold 1/images/fold1/types.npy")
masks = np.load("dataset/Fold1/Fold 1/masks/fold1/masks.npy")

print("First Sample Tissue Label:", types[0])

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(images[0])
plt.title("Histopathology Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(masks[0][:,:,0], cmap="gray")
plt.title("Mask")
plt.axis("off")

plt.show()