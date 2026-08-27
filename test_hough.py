import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from myEdgeFilter import myEdgeFilter
from myHoughTransform import myHoughTransform

# load and prep the image, same as before
img = Image.open('data/img01.jpg').convert('L')
img0 = np.array(img, dtype=float) / 255.0

# run edge detection first — Hough needs an edge map as input, not the raw image
sigma = 2
edges = myEdgeFilter(img0, sigma)

# run the Hough transform
threshold = 0.1
rhoRes = 2
thetaRes = np.pi / 180
H, rhoScale, thetaScale = myHoughTransform(edges, threshold, rhoRes, thetaRes)

# visualize edge map and accumulator side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(edges, cmap='gray')
axes[0].set_title('Edges')
axes[0].axis('off')

axes[1].imshow(H, cmap='gray', aspect='auto')
axes[1].set_title('Hough Accumulator (H)')
axes[1].set_xlabel('theta index')
axes[1].set_ylabel('rho index')

plt.tight_layout()
plt.show()

print("H shape:", H.shape)
print("Max votes:", H.max())