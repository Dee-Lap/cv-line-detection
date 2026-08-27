import numpy

def myHoughTransform(Im, threshold, rhoRes, thetaRes):
    rows, cols = Im.shape

    rhoMax = numpy.sqrt(rows**2 + cols**2)
    rhoScale = numpy.arange(0, rhoMax, rhoRes)
    thetaScale = numpy.arange(0, 2 * numpy.pi, thetaRes)

    H = numpy.zeros((len(rhoScale), len(thetaScale)))

    ys, xs = numpy.where(Im > threshold)

    for x, y in zip(xs, ys):
        rho_vals = x * numpy.cos(thetaScale) + y * numpy.sin(thetaScale)

        for tIndex, rho in enumerate(rho_vals):
            if rho >= 0:
                rIndex = int(round(rho / rhoRes))
                if rIndex < len(rhoScale):   # guard against rounding past the last bin
                    H[rIndex, tIndex] += 1

    return H, rhoScale, thetaScale