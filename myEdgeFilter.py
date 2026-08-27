import numpy
from myImageFilter import myImageFilter

def myEdgeFilter(img0, sigma):
    #gaussian smoothing kernel
    hsize = 2 * int(numpy.ceil(3 * sigma)) + 1
    half = hsize // 2
    ax = numpy.arange(-half, half + 1)
    xx, yy = numpy.meshgrid(ax, ax)
    G = numpy.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    G = G / G.sum()

    #smoothing image to reduce noise
    img_smooth = myImageFilter(img0, G)

    #Sobel filters
    sobel_x = numpy.array([[1, 0, -1],
                           [2, 0, -2],
                           [1, 0, -1]])
    sobel_y = numpy.array([[1, 2, 1],
                            [0, 0, 0],
                            [-1, -2, -1]])

    imgx = myImageFilter(img_smooth, sobel_x)
    imgy = myImageFilter(img_smooth, sobel_y)

    #converting vector components
    magnitude = numpy.sqrt(imgx**2 + imgy**2)
    angle = numpy.degrees(numpy.arctan2(imgy, imgx)) % 180

    #thin edges to 1 pixel wide
    image1 = numpy.zeros_like(magnitude)
    rows, cols = magnitude.shape

    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            a = angle[i, j]

            if (a < 22.5) or (a >= 157.5):
                n1, n2 = magnitude[i, j-1], magnitude[i, j+1]
            elif a < 67.5:
                n1, n2 = magnitude[i-1, j+1], magnitude[i+1, j-1]
            elif a < 112.5:
                n1, n2 = magnitude[i-1, j], magnitude[i+1, j]
            else:
                n1, n2 = magnitude[i-1, j-1], magnitude[i+1, j+1]

            if magnitude[i, j] >= n1 and magnitude[i, j] >= n2:
                image1[i, j] = magnitude[i, j]

    return image1