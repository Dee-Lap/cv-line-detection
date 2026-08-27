import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from myEdgeFilter import myEdgeFilter

# load an image and convert to grayscale
img = Image.open('data/img01.jpg').convert('L')   # 'L' = 8-bit grayscale
img0 = np.array(img, dtype=float) / 255.0          # normalize to 0-1 range

# run your edge filter
sigma = 2
edges = myEdgeFilter(img0, sigma)

# show original and edges side by side
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(img0, cmap='gray')
axes[0].set_title('Original')
axes[0].axis('off')

axes[1].imshow(edges, cmap='gray')
axes[1].set_title('Edges (sigma={})'.format(sigma))
axes[1].axis('off')

plt.tight_layout()
plt.show()