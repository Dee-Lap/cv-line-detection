import numpy as np
from myImageFilter import myImageFilter

img0 = np.random.rand(10, 10)
h = np.ones((3,3)) / 9  # simple averaging filter

img1 = myImageFilter(img0, h)
print(img0.shape, img1.shape)   # should match
print(img1)