"""Canonical profile orientation and normalisation."""

import numpy as np


def canonicalise_profile(dists, heights, min_points=6, tol=1e-9):
    """Align a ridge-flank profile for analysis or fitting.

    Steps:
    1. Translate so the recorded crest sample sits at x = 0.
    2. Mirror distances if the floodplain end is landward (x[-1] < 0).
    3. Reverse both arrays if the crest sample is lower than the
       floodplain (ensures h[0] >= h[-1]).
    4. Reject profiles with non-monotonic distances after adjustment.
    5. Anchor floodplain elevation to h = 0 and clip tiny negatives.
    6. Reject zero-width profiles.

    Returns
    -------
    (x, h) : tuple of np.ndarray
        Canonicalised distance and height arrays.
    None
        If the profile is unusable.
    """
    x = np.asarray(dists, float)
    h = np.asarray(heights, float)

    if x.size < min_points or h.size < min_points or x.size != h.size:
        return None
    if not (np.isfinite(x).all() and np.isfinite(h).all()):
        return None

    # 1. Translate crest to x = 0
    x = x - x[0]

    # 2. Mirror if floodplain is landward
    if x[-1] < -tol:
        x = -x
        x = x - x[0]

    # 3. Flip if crest is lower than floodplain
    if h[0] < h[-1]:
        x, h = x[::-1], h[::-1]
        x = x - x[0]

    # 4. Reject non-monotonic distances
    if np.any(np.diff(x) <= tol):
        return None

    # 5. Anchor floodplain to h = 0
    h = h - h[-1]
    h[h < 0] = 0

    # 6. Zero-width check
    if x[-1] <= tol:
        return None

    return x, h
