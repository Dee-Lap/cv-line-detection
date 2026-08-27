import numpy

def myImageFilter(img0, h):
    kRow = h.shape[0] // 2
    kCol = h.shape[1] // 2
    pad_width = ((kRow, kRow), (kCol, kCol))
    padding = numpy.pad(img0, pad_width, mode='edge')
    
    h_flipped = numpy.flip(h)  
    
    image1 = numpy.zeros(img0.shape)
    
    for i in range(0, h.shape[0]):    
        for j in range(0, h.shape[1]):  
            image1 += h_flipped[i, j] * padding[i : i + img0.shape[0], j : j + img0.shape[1]]
    
    return image1
    


