"""Geometric parameter histograms (W_M, H_M, W_AR, H_AR, S_r, beta, gamma, Lambda).

Ported from alluvial_ridges/plot_geometric_histograms.py.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils.io import load_flanks

logger = logging.getLogger(__name__)
FLANKS_ARTIFACT = "local_regeneration"


def _load_data() -> pd.DataFrame:
    df = load_flanks(artifact=FLANKS_ARTIFACT)
    df = df[df["side"].isin([1, 2])]
    return df


def make_figure(config: Optional[Dict[str, Any]] = None) -> Path:
    """Create 4x2 histogram figure of geometric parameters."""
    output_dir = (
        Path(config.get("analysis", {}).get("plots_dir", "output/figures"))
        if config
        else Path("output/figures")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    mpl.rcParams.update(
        {
            "text.usetex": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )

    df = _load_data()
    if df.empty:
        logger.error("No data for histograms.")
        return output_dir / "geometric_parameter_histograms.png"

    fig, axes = plt.subplots(4, 2, figsize=(4, 6))
    axes = axes.flatten()

    def _ridge_height(row):
        try:
            s = int(row["side"])
        except Exception:
            return np.nan
        if s == 1:
            return row["ridge1_elevation"] - row["floodplain1_elevation"]
        elif s == 2:
            return row["ridge2_elevation"] - row["floodplain2_elevation"]
        return np.nan

    def _half_width(row):
        try:
            s = int(row["side"])
        except Exception:
            return np.nan
        if s == 1:
            return abs(row["ridge1_dist_along"] - row["floodplain1_dist_along"])
        elif s == 2:
            return abs(row["ridge2_dist_along"] - row["floodplain2_dist_along"])
        return np.nan

    def _flank_val(row, cols):
        try:
            s = int(row["side"])
        except Exception:
            return np.nan
        return row[cols[0]] if s == 1 else row[cols[1]]

    # (param_key, x-axis label, column spec)
    param_specs = [
        (r"$W_M$", r"Channel Width ($W_M$)", "width"),
        (r"$H_M$", r"Channel Depth ($H_M$)", "XGB_depth"),
        (r"$W_{AR}$", r"Ridge Half-Width ($W_{AR}$)", "half_width"),
        (r"$H_{AR}$", r"Ridge Height ($H_{AR}$)", "recalc_height"),
        (r"$S_{AR}$", r"Ridge Slope $S_{AR}$ (m/m)", ("ridge1_slope", "ridge2_slope")),
        (
            r"$\beta$",
            r"Superelevation ($\beta$)",
            ("superelevation1", "superelevation2"),
        ),
        (r"$\gamma$", r"Gradient Advantage ($\gamma$)", ("gamma1", "gamma2")),
        (r"$\Lambda$", r"Avulsion Potential ($\Lambda$)", "lambda_per_flank"),
    ]

    panel_letters = [chr(65 + i) for i in range(len(axes))]
    for i, (param_key, xlabel_text, col) in enumerate(param_specs):
        ax = axes[i]
        ax.annotate(
            panel_letters[i],
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(6, 10),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            va="top",
            ha="right",
        )

        if col == "half_width":
            data = df.apply(_half_width, axis=1)
        elif col == "recalc_height":
            data = df.apply(_ridge_height, axis=1)
            data = data[data > 0]
        elif col == "lambda_per_flank":
            beta = df.apply(lambda r: _flank_val(r, ("superelevation1", "superelevation2")), axis=1)
            gamma = df.apply(lambda r: _flank_val(r, ("gamma1", "gamma2")), axis=1)
            data = beta * gamma
        elif isinstance(col, tuple):
            data = df.apply(lambda r, c=col: _flank_val(r, c), axis=1)
        else:
            data = df[col]

        data = pd.to_numeric(data, errors="coerce").dropna().values
        if len(data) == 0:
            ax.text(
                0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes
            )
            continue

        data = np.asarray(data, dtype=np.float64)
        # Stats on unfiltered data; IQR clip only for histogram visualization
        med = np.median(data)
        nmad = 1.4826 * np.median(np.abs(data - med))
        q1, q3 = np.percentile(data, [25, 75])
        iqr = q3 - q1
        if iqr > 0:
            data_f = data[(data >= q1 - 1.5 * iqr) & (data <= q3 + 1.5 * iqr)]
        else:
            data_f = data

        if len(data_f) > 0:
            sns.histplot(data=data_f, ax=ax, bins=40, color="#CC79A7")
            # Format stats text — scientific notation for slope
            if param_key == r"$S_{AR}$":
                stats_text = f"Median: {med:.2e}\nNMAD: {nmad:.2e}\nn = {len(data)}"
            else:
                stats_text = f"Median: {med:.2f}\nNMAD: {nmad:.2f}\nn = {len(data)}"
            # H_M stats box goes top-left; all others top-right
            if param_key == r"$H_M$":
                ax.text(
                    0.05,
                    0.95,
                    stats_text,
                    transform=ax.transAxes,
                    fontsize=7,
                    va="top",
                    ha="left",
                    bbox=dict(
                        boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, lw=0.3
                    ),
                )
            else:
                ax.text(
                    0.95,
                    0.95,
                    stats_text,
                    transform=ax.transAxes,
                    fontsize=7,
                    va="top",
                    ha="right",
                    bbox=dict(
                        boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, lw=0.3
                    ),
                )

        # Special x-limits
        if param_key == r"$\beta$" and len(data_f) > 0:
            data_max = np.max(data_f)
            right_lim = max(1.1, min(data_max * 1.05, 10.0))
            ax.set_xlim(left=-0.05 * right_lim, right=right_lim)
        elif param_key == r"$S_{AR}$" and len(data_f) > 0:
            upper_lim = min(np.max(data_f) * 1.05, 0.1)
            ax.set_xlim(left=-0.05 * upper_lim, right=upper_lim)
        elif param_key == r"$W_{AR}$":
            ax.set_xlim(left=0)

        ax.set_xlabel(xlabel_text)
        ax.set_ylabel("Count")

    plt.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.8, w_pad=0.5)
    out_path = output_dir / "geometric_parameter_histograms.png"
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    fig.savefig(str(out_path.with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved geometric histograms: %s", out_path)
    return out_path
