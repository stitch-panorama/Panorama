import numpy as np

from stitcher.crop import largest_valid_rectangle


def test_largest_valid_rectangle():
    mask = np.zeros((100, 200), bool)
    mask[10:90, 20:180] = True
    mask[10:30, 150:180] = False                 # notch in the top-right corner
    x0, y0, x1, y1 = largest_valid_rectangle(mask, step=1)
    assert mask[y0:y1, x0:x1].all()
    assert (x1 - x0) * (y1 - y0) >= 80 * 130