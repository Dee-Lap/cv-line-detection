import numpy
from scipy.ndimage import maximum_filter

def myHoughLines(H, nLines):
    #non max suppression
    neighborhood_size = 5 
    local_max = maximum_filter(H, size=neighborhood_size) == H
    H_suppressed = H * local_max
    #pick the nLines strongest remaining peaks
    flat_indices = numpy.argsort(H_suppressed, axis=None)[::-1][:nLines]
    rho_idx, theta_idx = numpy.unravel_index(flat_indices, H.shape)
    rhos = rho_idx
    thetas = theta_idx
    return rhos, thetas