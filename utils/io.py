"""I/O helpers for loading named manuscript and revised workflow artifacts."""

import csv
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from utils.provenance import resolve_fit_results_path, resolve_flanks_path

logger = logging.getLogger(__name__)


def load_flanks(
    path: Optional[str] = None,
    usecols: Optional[list] = None,
    artifact: str = "manuscript_baseline",
) -> pd.DataFrame:
    """Load a named physically-plausible flanks CSV.

    When *usecols* includes the stringified-array columns (``dists``,
    ``heights``), ``QUOTE_NONE`` + backslash escape is used so that
    embedded quotes/newlines inside those arrays are parsed correctly.

    When those columns are **not** requested, default pandas parsing is
    used — this avoids a row-splitting bug where ``QUOTE_NONE`` mode
    misinterprets array contents and inflates the row count.
    """
    path = resolve_flanks_path(artifact) if path is None else Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Flanks file not found: {path}")

    array_cols = {"dists", "heights"}
    needs_quote_none = usecols is None or bool(array_cols & set(usecols))

    if needs_quote_none:
        kwargs = dict(
            dtype={"dists": str, "heights": str},
            quoting=csv.QUOTE_NONE,
            escapechar="\\",
            engine="python",
            on_bad_lines="skip",
        )
        if usecols is not None:
            dtype_override = {}
            for col in array_cols:
                if col in usecols:
                    dtype_override[col] = str
            kwargs["dtype"] = dtype_override if dtype_override else None
            kwargs["usecols"] = usecols
    else:
        kwargs = dict(usecols=usecols, low_memory=False)

    df = pd.read_csv(str(path), **kwargs)
    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def load_fit_results(
    path: Optional[str] = None,
    artifact: str = "manuscript_baseline",
) -> pd.DataFrame:
    """Load a named curve-fitting results CSV."""
    path = resolve_fit_results_path(artifact) if path is None else Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fit results file not found: {path}")
    df = pd.read_csv(str(path), low_memory=False)
    logger.info("Loaded %d rows from %s", len(df), path)
    return df
