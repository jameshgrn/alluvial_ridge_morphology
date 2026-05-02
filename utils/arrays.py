"""Array parsing utilities for stringified numpy arrays in CSV files."""

import re
import numpy as np


def parse_array(s):
    """Parse a string representation of a numpy array into a numpy array.

    Handles bracket-delimited strings, scientific notation, and passthrough
    for arrays/lists already in native form.
    """
    if isinstance(s, str):
        s_clean = s.replace("[", "").replace("]", "").replace("\n", " ")
        numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s_clean)
        try:
            return np.array([float(num) for num in numbers])
        except ValueError:
            return np.array([])
    elif isinstance(s, (np.ndarray, list, tuple)):
        return np.array(s)
    return np.array([])
