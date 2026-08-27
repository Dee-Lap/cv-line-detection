import numpy as np

def drawLine(img, start, stop):
    start = np.array(start, dtype=float)
    stop = np.array(stop, dtype=float)

    dist = np.linalg.norm(stop - start)
    delta = 0.05 / dist
    t = np.arange(0, 1 + delta, delta)

    x = start[0] + t * (stop[0] - start[0])
    y = start[1] + t * (stop[1] - start[1])

    # if grayscale, convert to 3-channel so we can draw in color
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)

    # if stored as 0-255 integers, convert to 0-1 float range
    if img.dtype == np.uint8:
        img = img.astype(float) / 255.0

    x = np.round(x).astype(int)
    y = np.round(y).astype(int)

    # clip to valid pixel range in case rounding pushes slightly out of bounds
    x = np.clip(x, 0, img.shape[1] - 1)
    y = np.clip(y, 0, img.shape[0] - 1)

    img[y, x, 0] = 0   # R
    img[y, x, 1] = 1   # G
    img[y, x, 2] = 0   # B

    return img