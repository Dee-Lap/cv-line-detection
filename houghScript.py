import os
import glob
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from myEdgeFilter import myEdgeFilter
from myHoughTransform import myHoughTransform
from myHoughLines import myHoughLines
from drawLine import drawLine

datadir = 'data'
resultsdir = 'results'
os.makedirs(resultsdir, exist_ok=True)

# parameters
sigma = 2
threshold = 0.08
rhoRes = 2
thetaRes = np.pi / 90
nLines = 50


def houghlines_simple(edge_mask, rhos, thetas, fill_gap=5, min_length=10):
    #Simplified stand-in for MATLAB's houghlines, where we walk along each detected
    #(rho, theta) line, finds contiguous runs of edge pixels (tolerating small
    #gaps), and keeps runs at least min_length long.
    #Returns a list of (point1, point2) pixel-coordinate pairs.
    
    rows, cols = edge_mask.shape
    segments = []

    for rho, theta in zip(rhos, thetas): 
        dx, dy = -np.sin(theta), np.cos(theta)   # direction along the line
        x0, y0 = rho * np.cos(theta), rho * np.sin(theta)  # closest point to origin

        length = int(np.ceil(np.sqrt(rows**2 + cols**2)))
        t_vals = np.arange(-length, length)

        xs = np.round(x0 + t_vals * dx).astype(int)
        ys = np.round(y0 + t_vals * dy).astype(int)

        valid = (xs >= 0) & (xs < cols) & (ys >= 0) & (ys < rows)
        xs, ys, t_vals = xs[valid], ys[valid], t_vals[valid]

        on_edge = edge_mask[ys, xs]

        run_start, gap_count = None, 0
        for i in range(len(on_edge)):
            if on_edge[i]:
                if run_start is None:
                    run_start = i
                gap_count = 0
            elif run_start is not None:
                gap_count += 1
                if gap_count > fill_gap:
                    run_end = i - gap_count
                    if t_vals[run_end] - t_vals[run_start] >= min_length:
                        segments.append(((xs[run_start], ys[run_start]),
                                          (xs[run_end], ys[run_end])))
                    run_start, gap_count = None, 0

        if run_start is not None:
            run_end = len(on_edge) - 1 - gap_count
            if run_end > run_start and t_vals[run_end] - t_vals[run_start] >= min_length:
                segments.append(((xs[run_start], ys[run_start]),
                                  (xs[run_end], ys[run_end])))

    return segments


imglist = glob.glob(os.path.join(datadir, '*.jpg'))

for imgpath in imglist:
    imgname = os.path.splitext(os.path.basename(imgpath))[0]

    # read in images
    raw = np.array(Image.open(imgpath))
    if raw.ndim == 3:
        img = np.array(Image.open(imgpath).convert('L'))
    else:
        img = raw
    img = img.astype(float) / 255.0

    Im = myEdgeFilter(img, sigma)
    H, rhoScale, thetaScale = myHoughTransform(Im, threshold, rhoRes, thetaRes)
    rho_idx, theta_idx = myHoughLines(H, nLines)
    rhos = rhoScale[rho_idx]
    thetas = thetaScale[theta_idx]

    edge_mask = Im > threshold
    lines = houghlines_simple(edge_mask, rhos, thetas, fill_gap=9, min_length=10)

    #saving output to files
    fname = os.path.join(resultsdir, f'{imgname}_01edge.png')
    plt.imsave(fname, np.sqrt(Im / Im.max()), cmap='gray')

    fname = os.path.join(resultsdir, f'{imgname}_02threshold.png')
    plt.imsave(fname, edge_mask, cmap='gray')

    fname = os.path.join(resultsdir, f'{imgname}_03hough.png')
    plt.imsave(fname, H / H.max(), cmap='gray')

    fname = os.path.join(resultsdir, f'{imgname}_04lines.png')
    img2 = np.stack([img, img, img], axis=-1)
    for p1, p2 in lines:
        img2 = drawLine(img2, p1, p2)
    plt.imsave(fname, np.clip(img2, 0, 1))

    print(f'Processed {imgname}: found {len(lines)} line segments')