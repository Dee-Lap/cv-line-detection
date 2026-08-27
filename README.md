# CV Line Detection

A complete line-detection pipeline implemented from scratch in Python. Detects straight line segments in images using convolution, edge detection, and the Hough Transform—without relying on built-in functions like `conv2`, `imfilter`, or `edge`.

---

## Overview

This project implements a full computer vision pipeline in five stages:

1. **Convolution** – Custom 2D convolution with edge padding (`myImageFilter`)
2. **Edge Detection** – Gaussian smoothing, Sobel gradients, and non-maximum suppression (`myEdgeFilter`)
3. **Hough Transform** – Voting accumulator for line detection (`myHoughTransform`)
4. **Line Finding** – Peak detection with non-maximum suppression (`myHoughLines`)
5. **Segment Pruning** – Custom line segment extraction (`myHoughLineSegments` - extra credit)

Every function is implemented from scratch—no OpenCV, no built-in vision libraries.

---

## Tech Stack

- Python 3.10+
- NumPy – Array operations
- SciPy – Image filtering utilities
- Matplotlib – Visualization
- Pillow – Image I/O

---

## Project Structure

```
cv-line-detection/
├── myImageFilter.py          # 2D convolution with edge padding
├── myEdgeFilter.py           # Gaussian smoothing + Sobel + NMS
├── myHoughTransform.py       # Hough accumulator voting
├── myHoughLines.py           # Peak finding with NMS
├── myHoughLineSegments.py    # Custom segment pruning (extra credit)
├── houghScript.py            # Main pipeline script
├── data/                     # Test images (not included)
├── results/                  # Output images (generated at runtime)
├── README.md
└── requirements.txt
```

---

## How It Works

### 1. Convolution (`myImageFilter`)
- Pads the image using edge replication (no artificial zeros at borders)
- Flips the kernel (true convolution, not correlation)
- Vectorized implementation—loops over kernel positions, not pixels

### 2. Edge Detection (`myEdgeFilter`)
- Smooths the image with a Gaussian kernel to reduce noise
- Computes gradients using Sobel filters (X and Y directions)
- Applies non-maximum suppression to thin edges to single-pixel width

### 3. Hough Transform (`myHoughTransform`)
- Edge pixels vote for all possible lines passing through them
- Accumulator uses `ρ = x·cos(θ) + y·sin(θ)` parametrization
- Supports configurable resolution (`rhoRes`, `thetaRes`)

### 4. Line Finding (`myHoughLines`)
- Applies non-maximum suppression to the accumulator (5×5 window)
- Returns the strongest `nLines` peaks

### 5. Segment Pruning (`myHoughLineSegments`)
- Walks along each detected line through the image
- Tracks contiguous runs of edge pixels
- Tolerates small gaps (`fill_gap`) and discards short segments (`min_length`)

---

## Results

The pipeline was tested on 9 provided images + 5 custom images. Parameter tuning revealed a fundamental tradeoff:

- **Edge threshold** – Higher values filter out noise but may miss weak edges
- **Gap tolerance** – Higher values connect broken lines but may create false positives

Sample output:

| Before Tuning | After Tuning |
|---|---|
| ![Before](img08beforetuning.png) | ![After](results/img08_04lines.png) |

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/Dee-Lap/cv-line-detection.git
cd cv-line-detection

# Install dependencies
pip install -r requirements.txt

# Run the pipeline on all test images
python houghScript.py
```

---

## Parameters

| Parameter | Description | Default |
|---|---|---|
| `sigma` | Gaussian blur standard deviation | 2 |
| `threshold` | Edge magnitude threshold | 0.08 |
| `rhoRes` | Hough accumulator resolution (rho) | 2 |
| `thetaRes` | Hough accumulator resolution (theta) | π/90 |
| `nLines` | Number of lines to detect | 50 |
| `fill_gap` | Max gap to bridge in a line segment | 9 |
| `min_length` | Minimum segment length to keep | 10 |

---

## What I Learned

- The tradeoff between edge threshold and gap tolerance in real-world scenes
- How to translate MATLAB to Python efficiently
- How to think about algorithm performance and parameter tuning
- The importance of testing on diverse image types (manufactured vs. natural scenes)

---

## Acknowledgments

Adapted from an assignment originally designed by Ioannis Gkioulekas.  
Translated from MATLAB to Python and extended with custom segment pruning.

---

## License

This project is for educational and portfolio purposes.
