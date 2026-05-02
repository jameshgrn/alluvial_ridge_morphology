"""Shape classification figure (Figure 10).

Ported from alluvial_ridges/classify_ridge_profile_shapes.py.

5-panel figure:
  A  FABDEM curvature histogram (blue/red gradient, percentage)
  B  ICESat-2 curvature histogram (N=28, same colour scheme)
  C  Strongly convex archetype profiles (5 overlaid)
  D  Quasi-linear archetype profiles
  E  Strongly concave archetype profiles
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.arrays import parse_array
from utils.provenance import resolve_classified_path

logger = logging.getLogger(__name__)


# ── Colour helpers ─────────────────────────────────────────────────────────

def _curvature_color(center: float):
    """Return RGB tuple: blue tones for concave (>0), red for convex (<0)."""
    intensity = min(abs(center) / 5.0, 1.0)
    if center > 0:  # concave → blue
        return (0.2, 0.4 + 0.4 * intensity, 0.8 + 0.2 * intensity)
    else:  # convex → red
        return (0.8 + 0.2 * intensity, 0.2, 0.2 + 0.2 * intensity)


def _normalize_stored_profile(x_grid_str, h_smooth_str):
    """Parse stored profile arrays and normalise to [0, 1].

    Returns (x_norm, h_norm) or (None, None) on failure.
    """
    try:
        x = parse_array(x_grid_str)
        h = parse_array(h_smooth_str)
    except Exception:
        return None, None

    if x is None or h is None or len(x) < 6:
        return None, None

    x_range = x.max() - x.min()
    h_range = h.max() - h.min()
    if x_range < 1e-9 or h_range < 1e-9:
        return None, None

    x_norm = (x - x.min()) / x_range
    h_norm = (h - h.min()) / h_range
    return x_norm, h_norm


# ── Main figure ────────────────────────────────────────────────────────────

def make_figure(config: Optional[Dict[str, Any]] = None) -> Path:
    """Create 5-panel shape classification figure."""
    output_dir = Path(config.get("analysis", {}).get("plots_dir", "output/figures")) if config else Path("output/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "Figure10_shape_classification.png"

    try:
        classified_path = resolve_classified_path()
    except FileNotFoundError:
        logger.warning("Classified flanks data not found.")
        return out_path

    df = pd.read_csv(classified_path)

    a_vals = df["a_global"].dropna()
    if len(a_vals) == 0:
        logger.warning("No a_global values.")
        return out_path

    # ── Layout: A (large top), B (small below), C-D-E row at bottom
    fig = plt.figure(figsize=(10, 9))

    # 4 rows: A spans rows 0-1, B = row 2, C-D-E = row 3
    gs = fig.add_gridspec(4, 3, height_ratios=[3, 3, 1.2, 2],
                          hspace=0.4, wspace=0.3)

    ax_a = fig.add_subplot(gs[0:2, :])   # FABDEM histogram (top, full width)
    ax_b = fig.add_subplot(gs[2, :])      # ICESat-2 histogram (narrow strip)
    ax_c = fig.add_subplot(gs[3, 0])      # Strongly Convex
    ax_d = fig.add_subplot(gs[3, 1])      # Quasi-Linear
    ax_e = fig.add_subplot(gs[3, 2])      # Strongly Concave

    # ── Panel A: FABDEM curvature histogram (percentage) ───────────────
    bins = np.linspace(-25, 25, 101)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    counts_hist, _ = np.histogram(a_vals, bins=bins)
    total = len(a_vals)
    pcts = (counts_hist / total) * 100

    for i, (pct, ctr) in enumerate(zip(pcts, bin_centers)):
        if pct > 0:
            ax_a.bar(ctr, pct, width=bins[1] - bins[0],
                     color=_curvature_color(ctr), alpha=0.8,
                     edgecolor="white", linewidth=0.5)

    ax_a.axvline(0, color="black", ls="--", alpha=0.7, lw=1,
                 label="Zero Curvature (Linear)")
    mean_a = a_vals.mean()
    ax_a.axvline(mean_a, color="orange", ls="--", alpha=0.8, lw=1.5,
                 label=f"Mean ($a_{{global}}$ = {mean_a:.3f}), N = {total:,}")
    ax_a.set_xlabel("Curvature Coefficient ($a_{global}$)", fontsize=12)
    ax_a.set_ylabel("FABDEM (%)", fontsize=12)
    ax_a.set_xlim(-15, 15)
    ax_a.grid(axis="y", ls="--", alpha=0.3)
    ax_a.legend(fontsize=9)

    # ── Panel B: ICESat-2 curvature histogram (hardcoded N=28) ─────────
    is2_centers = np.array([-1.2252, -1.0257, -0.8261, -0.6265, -0.4270,
                            -0.2274, -0.0279,  0.1717,  0.3713,  0.5708,
                             0.7704,  0.9699,  1.1695,  1.3691,  1.5686])
    is2_pcts = np.array([3.57, 0.00, 3.57, 7.14, 7.14, 10.71, 7.14,
                         14.29, 10.71, 10.71, 7.14, 3.57, 3.57, 3.57, 7.14])
    is2_mean = np.average(is2_centers, weights=is2_pcts)

    for i, (pct, ctr) in enumerate(zip(is2_pcts, is2_centers)):
        if pct > 0:
            ax_b.bar(ctr, pct, width=0.2, color=_curvature_color(ctr),
                     alpha=0.8, edgecolor="white", linewidth=0.5)

    ax_b.axvline(0, color="black", ls="--", alpha=0.7, lw=1,
                 label="Zero Curvature (Linear)")
    ax_b.axvline(is2_mean, color="orange", ls="--", alpha=0.8, lw=1.5,
                 label=f"Mean ($a_{{global}}$ = {is2_mean:.3f}), N = 28")
    ax_b.set_xlim(-15, 15)
    ax_b.set_ylabel("ICESat-2\n(%)", fontsize=10)
    ax_b.set_ylim(0, max(is2_pcts) * 1.1)
    ax_b.tick_params(axis="x", labelbottom=False)
    ax_b.legend(fontsize=8)
    ax_b.grid(axis="y", ls="--", alpha=0.3)

    # ── Panels C-E: archetype profiles ─────────────────────────────────
    n_plot = 5

    # Filter to rows that have valid a_global and stored smoothed profiles
    valid = df[
        df["a_global"].notna() &
        df["x_grid_real"].notna() &
        df["h_smooth_post"].notna()
    ].copy()

    # Strongly convex: a_global < -1, nrmse < 0.08, amplitude > 2m
    min_amp = 2.0
    convex_cand = valid[
        (valid["a_global"] < -1.0) & (valid["a_global"] > -25.0) &
        (valid["nrmse_shape"] < 0.08) & (valid["amplitude_shape"] > min_amp) &
        (valid["very_initial_slope"] > -0.1)  # filter degenerate spikes
    ].sort_values("a_global", ascending=True)

    # Quasi-linear: |a_global| < 0.15, nrmse < 0.05
    linear_cand = valid[
        (valid["a_global"].abs() < 0.15) &
        (valid["nrmse_shape"] < 0.05) & (valid["amplitude_shape"] > min_amp)
    ].copy()
    linear_cand["a_abs"] = linear_cand["a_global"].abs()
    linear_cand = linear_cand.sort_values(["nrmse_shape", "a_abs"])

    # Strongly concave: a_global > 5, nrmse < 0.05
    concave_cand = valid[
        (valid["a_global"] > 5.0) & (valid["a_global"] < 25.0) &
        (valid["nrmse_shape"] < 0.05) & (valid["amplitude_shape"] > min_amp)
    ].sort_values("a_global", ascending=False)

    panel_map = [
        (ax_c, "C. Strongly Convex", convex_cand),
        (ax_d, "D. Quasi-Linear", linear_cand),
        (ax_e, "E. Strongly Concave", concave_cand),
    ]

    for ax, title, cands in panel_map:
        if len(cands) == 0:
            ax.text(0.5, 0.5, "No examples found", ha="center", va="center", fontsize=9)
        else:
            # Select evenly spaced candidates
            if len(cands) >= n_plot:
                step = max(1, len(cands) // n_plot)
                selected = cands.iloc[::step].head(n_plot)
            else:
                selected = cands.head(n_plot)

            for _, row in selected.iterrows():
                xn, hn = _normalize_stored_profile(row["x_grid_real"], row["h_smooth_post"])
                if xn is not None:
                    ax.plot(xn, hn, lw=2)

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Normalized Distance", fontsize=10)
        ax.tick_params(labelsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    ax_c.set_ylabel("Normalized Height", fontsize=10)

    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    fig.savefig(str(out_path.with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved shape classification figure: %s", out_path)
    return out_path
