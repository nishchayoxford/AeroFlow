"""TMR sharp NACA 0012. x is in chords, measured from the leading edge."""

import numpy as np


def thickness(x):
    x = np.asarray(x)
    scale = 1.008930411365
    z = np.clip(x, 0.0, 1.0) * scale
    h = (
        0.6
        / scale
        * (0.2969 * np.sqrt(z) - 0.126 * z - 0.3516 * z**2 + 0.2843 * z**3 - 0.1015 * z**4)
    )
    return np.where((x > 0) & (x < 1), h, 0.0)
