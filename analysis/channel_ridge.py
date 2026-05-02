"""Channel-ridge scaling analysis (W_AR vs W_M, H_AR vs H_M, etc.).

Ported from alluvial_ridges/analyze_channel_ridge_scaling.py.
Produces the 2x3 multi-panel channel-ridge scaling figure.

Display points are binned medians with error bars. Fit lines are OLS on
raw flanks so the reported slopes are consistent with the manuscript's
cross-system inference, while the binned medians remain a compact visual
summary.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
import numpy as np
import pandas as pd

from utils.io import load_flanks
from utils.rivers import RIVER_GROUPS, CHANNEL_PATTERNS, setting_colors
from utils.stats import calculate_scaling_parameters, compute_binned_medians

logger = logging.getLogger(__name__)
FLANKS_ARTIFACT = "local_regeneration"


MIN_WIDTH = 10.0
MAX_WIDTH = 10000.0
MIN_HEIGHT = 0.1
MAX_HEIGHT = 40.0

# Group abbreviations for compact legend labels
_GROUP_ABBREV = {"Alluvial Plain": "AP", "Fan": "F", "Delta": "D"}


def _load_data() -> pd.DataFrame:
    """Load final flanks for submission-style channel-ridge scaling."""
    df = load_flanks(
        usecols=[
            "river_name",
            "ridge_height",
            "ridge_width",
            "width",
            "side",
            "XGB_depth",
            "slope",
            "corrected_discharge",
        ],
        artifact=FLANKS_ARTIFACT,
    )
    df["geomorphic_group"] = df["river_name"].map(RIVER_GROUPS)
    df["channel_pattern"] = df["river_name"].map(CHANNEL_PATTERNS)
    df["source"] = "CS"
    return df


def _get_bounds(data, tight=True, margin=0.05, extend_factor=2.0, min_override=None):
    """Compute data-driven axis bounds."""
    if len(data) == 0:
        return 1e-5, 1e5
    mn, mx = np.nanmin(data), np.nanmax(data)
    if tight:
        lower = max(1e-6, mn * (1 - margin))
        upper = mx * (1 + margin)
    else:
        lower = max(1e-6, mn / extend_factor)
        upper = mx * extend_factor
    if min_override is not None:
        lower = min_override
    return lower, upper


def make_figure(config: Optional[Dict[str, Any]] = None) -> Path:
    """Create the 2x3 channel-ridge scaling publication figure."""
    output_dir = (
        Path(config.get("analysis", {}).get("plots_dir", "output/figures"))
        if config
        else Path("output/figures")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    min_bin_count = 5
    nbins = 15

    df = _load_data()
    if df.empty:
        logger.error("No data for channel-ridge scaling.")
        return output_dir / "ridge_channel_scaling_publication_2x3_median_binned.png"

    colors = setting_colors()
    fig, axs = plt.subplots(2, 3, figsize=(6.5, 3.6))
    ax1, ax2, ax3 = axs[0, :]
    ax4, ax5, ax6 = axs[1, :]
    ax_list = [ax1, ax2, ax3, ax4, ax5, ax6]

    groups = ["Alluvial Plain", "Fan", "Delta"]

    # ---- Collect raw data per group (all-or-nothing filtering) ----
    group_raw = {
        g: {"cw": [], "rw": [], "cd": [], "rh": [], "s": [], "q": []} for g in groups
    }

    for _, row in df.iterrows():
        g = row["geomorphic_group"]
        if pd.isna(g) or g not in group_raw:
            continue

        cw = row["width"]
        rw = row["ridge_width"]
        cd = row["XGB_depth"]
        rh = row["ridge_height"]
        s = row["slope"]
        q = row["corrected_discharge"]

        # All-or-nothing: require all six to be valid and within bounds
        def _ok(v):
            return pd.notna(v) and np.isfinite(v)

        if not (_ok(cw) and _ok(rw) and _ok(cd) and _ok(rh) and _ok(s) and _ok(q)):
            continue
        if not (MIN_WIDTH <= cw <= MAX_WIDTH and MIN_WIDTH <= rw <= MAX_WIDTH):
            continue
        if not (MIN_HEIGHT <= rh <= MAX_HEIGHT and MIN_HEIGHT <= cd <= MAX_HEIGHT):
            continue
        if not (s > 0 and q > 0):
            continue

        specific_q = q / cw
        group_raw[g]["cw"].append(cw)
        group_raw[g]["rw"].append(rw)
        group_raw[g]["cd"].append(cd)
        group_raw[g]["rh"].append(rh)
        group_raw[g]["s"].append(s)
        group_raw[g]["q"].append(specific_q)

    # ---- Storage for overall median data per relationship ----
    overall = {
        "cw_ww": [],
        "rw_ww": [],
        "cnt_ww": [],
        "cd_hd": [],
        "rh_hd": [],
        "cnt_hd": [],
        "s_ws": [],
        "rw_ws": [],
        "cnt_ws": [],
        "s_hs": [],
        "rh_hs": [],
        "cnt_hs": [],
        "q_dw": [],
        "rw_dw": [],
        "cnt_dw": [],
        "q_dh": [],
        "rh_dh": [],
        "cnt_dh": [],
    }

    # Panel layout: [A: WW, B: WS, C: WQ, D: HD, E: HS, F: HQ]
    panel_xk = ["cw", "s", "q", "cd", "s", "q"]
    panel_yk = ["rw", "rw", "rw", "rh", "rh", "rh"]
    overall_xk = ["cw_ww", "s_ws", "q_dw", "cd_hd", "s_hs", "q_dh"]
    overall_yk = ["rw_ww", "rw_ws", "rw_dw", "rh_hd", "rh_hs", "rh_dh"]
    overall_ck = ["cnt_ww", "cnt_ws", "cnt_dw", "cnt_hd", "cnt_hs", "cnt_dh"]

    # ---- Per-group binning, error bars, and individual fits ----
    for g in groups:
        raw = group_raw[g]
        for pi in range(6):
            ax = ax_list[pi]
            raw_x = np.array(raw[panel_xk[pi]], dtype=float)
            raw_y = np.array(raw[panel_yk[pi]], dtype=float)
            valid = np.isfinite(raw_x) & np.isfinite(raw_y) & (raw_x > 0) & (raw_y > 0)
            raw_x, raw_y = raw_x[valid], raw_y[valid]

            med_x, med_y, lo, hi, cnt = compute_binned_medians(
                raw_x, raw_y, min_bin_count, nbins=nbins
            )
            if len(med_x) == 0:
                continue

            # Error bars
            y_err = [np.maximum(0, med_y - lo), np.maximum(0, hi - med_y)]
            ax.errorbar(
                med_x,
                med_y,
                yerr=y_err,
                color=colors[g],
                ecolor="black",
                fmt="o",
                alpha=0.9,
                label=g if pi == 0 else "",
                markersize=3,
                elinewidth=0.45,
                capsize=2.25,
                capthick=0.6,
                markeredgecolor="black",
                markeredgewidth=0.3,
                zorder=6,
            )

            # Accumulate for overall fits
            overall[overall_xk[pi]].extend(med_x)
            overall[overall_yk[pi]].extend(med_y)
            overall[overall_ck[pi]].extend(cnt)

            # Per-group dashed fit line with equation label.
            # WLS on binned medians, weighted by bin count.
            if len(med_x) >= 3:
                gp = calculate_scaling_parameters(
                    med_y,
                    med_x,
                    weights=cnt,
                    fit_type="WLS_Median",
                )
                if gp and callable(gp.get("power_law")):
                    x_fit_g = np.logspace(
                        np.log10(raw_x.min()), np.log10(raw_x.max()), 50
                    )
                    y_fit_g = gp["power_law"](x_fit_g)
                    prefactor = 10.0 ** gp["intercept"]
                    glabel = (
                        f"{_GROUP_ABBREV[g]}: "
                        rf"$y = {prefactor:.2f}\,x^{{{gp['slope']:.2f}}}$"
                    )
                    ax.plot(
                        x_fit_g,
                        y_fit_g,
                        "--",
                        color=colors[g],
                        linewidth=1.0,
                        alpha=0.7,
                        label=glabel,
                    )

    # ---- Overall WLS fits on binned medians + residual ribbon ----
    xlabels = [
        r"Channel Width $W_M$ (m)",
        r"Channel Slope $S_M$",
        r"Specific Discharge $Q/W_M$ (m²/s)",
        r"Channel Depth $H_M$ (m)",
        r"Channel Slope $S_M$",
        r"Specific Discharge $Q/W_M$ (m²/s)",
    ]
    ylabels = [r"Ridge Half-Width $W_{AR}$ (m)"] * 3 + [
        r"Ridge Height $H_{AR}$ (m)"
    ] * 3
    panel_labels = ["A", "B", "C", "D", "E", "F"]

    # Map panel index → raw keys for residual ribbon
    _raw_xk_for_ribbon = ["cw", "s", "q", "cd", "s", "q"]
    _raw_yk_for_ribbon = ["rw", "rw", "rw", "rh", "rh", "rh"]

    # Font sizes (min 10pt at journal print width)
    label_fs = 8
    tick_fs = 7
    legend_fs = 5.5
    panel_fs = 9

    # Legend location per panel
    _legend_locs = {
        0: "lower right",  # A
        1: "upper left",  # B
        2: "upper right",  # C
        3: "upper right",  # D
        4: "upper left",  # E
        5: "lower left",  # F
    }

    # Fixed axis limits per panel for clean journal presentation
    # [A: WAR vs WM, B: WAR vs SM, C: WAR vs Q/WM,
    #  D: HAR vs HM, E: HAR vs SM, F: HAR vs Q/WM]
    _xlims = [
        (5, 3000),      # A: W_M
        (3e-5, 5e-3),   # B: S_M
        (0.5, 200),     # C: Q/W_M — tighter
        (0.5, 30),      # D: H_M — start at 0.5 not 0.1
        (3e-5, 5e-3),   # E: S_M
        (0.5, 200),     # F: Q/W_M — tighter
    ]
    _ylims = [
        (30, 12000),    # A: W_AR — lower ymax
        (50, 15000),    # B: W_AR
        (100, 15000),   # C: W_AR — higher ymin
        (0.1, 50),      # D: H_AR — higher ymin
        (0.05, 60),     # E: H_AR — higher ymax to clear legend
        (0.05, 30),     # F: H_AR — lower ymax
    ]

    for pi in range(6):
        ax = ax_list[pi]
        ox = np.array(overall[overall_xk[pi]])
        oy = np.array(overall[overall_yk[pi]])
        oc = np.array(overall[overall_ck[pi]])

        # Re-extract raw points from the filtered rows for the residual ribbon.
        raw_x_all, raw_y_all = [], []
        for _, row in df.iterrows():
            g = row["geomorphic_group"]
            if pd.isna(g) or g not in group_raw:
                continue
            cw = row["width"]
            rw = row["ridge_width"]
            cd = row["XGB_depth"]
            rh = row["ridge_height"]
            s = row["slope"]
            q = row["corrected_discharge"]

            def _ok(v):
                return pd.notna(v) and np.isfinite(v)

            if not (_ok(cw) and _ok(rw) and _ok(cd) and _ok(rh) and _ok(s) and _ok(q)):
                continue
            if not (MIN_WIDTH <= cw <= MAX_WIDTH and MIN_WIDTH <= rw <= MAX_WIDTH):
                continue
            if not (MIN_HEIGHT <= rh <= MAX_HEIGHT and MIN_HEIGHT <= cd <= MAX_HEIGHT):
                continue
            if not (s > 0 and q > 0):
                continue
            specific_q = q / cw
            xvals = [cw, s, specific_q, cd, s, specific_q]
            yvals = [rw, rw, rw, rh, rh, rh]
            raw_x_all.append(xvals[pi])
            raw_y_all.append(yvals[pi])
        raw_x_arr = np.asarray(raw_x_all, dtype=float)
        raw_y_arr = np.asarray(raw_y_all, dtype=float)

        params = None
        if len(ox) >= 3:
            params = calculate_scaling_parameters(
                oy, ox, weights=oc, fit_type="WLS_Median"
            )
            if params and not callable(params.get("power_law")):
                params = None

        if params is not None:
            x_fit = np.logspace(np.log10(_xlims[pi][0]), np.log10(_xlims[pi][1]), 100)
            y_fit = params["power_law"](x_fit)

            # Build overall equation label
            prefactor_a = 10.0 ** params["intercept"]
            fit_eq = rf"$y = {prefactor_a:.2f}\,x^{{{params['slope']:.2f}}}$"
            ax.plot(x_fit, y_fit, "k-", linewidth=1.0, label=fit_eq)
            logger.info(
                "Panel %s OLS_Raw: slope=%.3f, R^2=%.3f",
                panel_labels[pi],
                params["slope"],
                params["r_squared"],
            )

            # ---- 16-84% residual ribbon ----
            vmask = (
                np.isfinite(raw_x_arr)
                & np.isfinite(raw_y_arr)
                & (raw_x_arr > 0)
                & (raw_y_arr > 0)
            )
            rx, ry = raw_x_arr[vmask], raw_y_arr[vmask]
            if len(rx) > 10:
                logx = np.log10(np.maximum(rx, 1e-12))
                logy = np.log10(np.maximum(ry, 1e-12))
                log_pred = params["intercept"] + params["slope"] * logx
                resid = logy - log_pred
                r16, r84 = np.percentile(resid, [16, 84])
                base = params["intercept"] + params["slope"] * np.log10(x_fit)
                band_lo = 10.0 ** (base + r16)
                band_hi = 10.0 ** (base + r84)
                ax.fill_between(
                    x_fit,
                    band_lo,
                    band_hi,
                    color="gray",
                    alpha=0.12,
                    linewidth=0.0,
                    zorder=4.2,
                    label="_nolegend_",
                )


        # Axis formatting
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabels[pi], fontsize=label_fs)
        ax.set_ylabel(ylabels[pi], fontsize=label_fs)
        ax.grid(True, which="both", ls="-", alpha=0.2, linewidth=0.5)
        ax.tick_params(axis="both", which="major", labelsize=tick_fs)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.xaxis.set_minor_locator(
            LogLocator(
                base=10, subs=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], numticks=10
            )
        )

        ax.set_xlim(_xlims[pi])
        ax.set_ylim(_ylims[pi])

        # Panel labels — B and E shifted right to avoid legend overlap
        if pi in (1, 4):
            ax.text(
                0.70,
                0.95,
                panel_labels[pi],
                transform=ax.transAxes,
                fontsize=panel_fs,
                fontweight="bold",
                va="top",
                ha="left",
            )
        else:
            ax.text(
                0.05,
                0.95,
                panel_labels[pi],
                transform=ax.transAxes,
                fontsize=panel_fs,
                fontweight="bold",
                va="top",
                ha="left",
            )

        # Per-panel legends: show only equation labels (fit lines)
        handles, labels = ax.get_legend_handles_labels()
        eq_handles, eq_labels = [], []
        for h, l in zip(handles, labels):
            if l and ("y = " in l or "R^2" in l):
                eq_handles.append(h)
                eq_labels.append(l)
        if eq_handles:
            ax.legend(
                eq_handles,
                eq_labels,
                fontsize=legend_fs,
                loc=_legend_locs.get(pi, "lower right"),
                frameon=True,
                fancybox=False,
                framealpha=0.8,
                edgecolor="gray",
                borderpad=0.2,
                labelspacing=0.2,
            )

    plt.tight_layout(pad=0.1, h_pad=0.5, w_pad=0.5)
    out_path = output_dir / "ridge_channel_scaling_publication_2x3_median_binned.png"
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    fig.savefig(str(out_path.with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved channel-ridge scaling figure: %s", out_path)
    return out_path
