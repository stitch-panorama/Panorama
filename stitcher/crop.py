import numpy as np


def largest_valid_rectangle(mask, step=4):
    """Largest axis-aligned rectangle lying entirely inside the True region of mask.
    Returns (x0, y0, x1, y1) in full-resolution pixels, x1 and y1 exclusive."""
    small = mask[::step, ::step]
    h, w = small.shape
    heights = np.zeros(w, dtype=int)
    best = (0, 0, 0, 0, 0)                      # area, x0, y0, x1, y1
    for y in range(h):
        heights = np.where(small[y], heights + 1, 0)
        stack = []                               # (start index, height), heights increasing
        for x in range(w + 1):
            cur = int(heights[x]) if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                s, hh = stack.pop()
                area = hh * (x - s)
                if area > best[0]:
                    best = (area, s, y - hh + 1, x, y + 1)
                start = s
            stack.append((start, cur))
    _, x0, y0, x1, y1 = best
    return x0 * step, y0 * step, x1 * step, y1 * step