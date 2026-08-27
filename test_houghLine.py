import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from myEdgeFilter import myEdgeFilter
from myHoughTransform import myHoughTransform
from myHoughLines import myHoughLines
from drawLine import drawLine

# load and prep image
img = Image.open('data/img01.jpg').convert('L')
img0 = np.array(img, dtype=float) / 255.0

# run the pipeline so far
sigma = 2
edges = myEdgeFilter(img0, sigma)

threshold = 0.1
rhoRes = 2
thetaRes = np.pi / 180
H, rhoScale, thetaScale = myHoughTransform(edges, threshold, rhoRes, thetaRes)

nLines = 10
rho_idx, theta_idx = myHoughLines(H, nLines)

# convert accumulator indices back into real rho/theta values
rhos = rhoScale[rho_idx]
thetas = thetaScale[theta_idx]

# draw each detected line on a color copy of the original image
img_lines = np.stack([img0, img0, img0], axis=-1)  # grayscale -> 3-channel

rows, cols = img0.shape
length = np.sqrt(rows**2 + cols**2)  # long enough to span the whole image

for rho, theta in zip(rhos, thetas):
    x0 = rho * np.cos(theta)
    y0 = rho * np.sin(theta)
    dx = -np.sin(theta)
    dy = np.cos(theta)

    start = (x0 - length * dx, y0 - length * dy)
    stop = (x0 + length * dx, y0 + length * dy)

    img_lines = drawLine(img_lines, start, stop)

plt.imshow(np.clip(img_lines, 0, 1))
plt.title(f'{nLines} strongest lines detected')
plt.axis('off')
plt.show()