"""The provisional foreground rule (decision I5, see docs/decisions.md)."""

import numpy as np

THRESHOLD = 127


def binarise_mask(a: np.ndarray) -> np.ndarray:
    """Boolean foreground: > 127 in every colour channel; alpha is ignored.

    The minimum over channels keeps stray pure-green pixels as background. A
    luminance conversion would turn them into foreground.
    """
    if a.ndim == 3:
        colour = a[..., :-1] if a.shape[2] in (2, 4) else a
        a = colour.min(axis=-1)
    return a > THRESHOLD
