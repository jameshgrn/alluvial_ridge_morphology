"""Ridge height vs half-width scaling analysis (H_AR ~ W_AR).

Produces the ridge_scaling_relationship figure.

All fits use WLS on 15 quantile-binned medians (weighted by bin count),
consistent with the channel-ridge scaling figure (channel_ridge.py).
LME validation is in Table S3.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from utils.io import load_flanks
from utils.rivers import RIVER_GROUPS, setting_colors
from utils.stats import (
    calculate_scaling_parameters,
    compute_binned_medians_with_spread,
)

logger = logging.getLogger(__name__)
FLANKS_ARTIFACT = "local_regeneration"

# Fallback axis limits (overridden by data range when possible)
_FALLBACK_MIN_WIDTH = 100.0
_FALLBACK_MAX_WIDTH = 7500.0


def _load_data() -> pd.DataFrame:
    """Load final flanks for ridge scaling analysis (v17c primary, IS2 fallback)."""
    df = load_flanks(
        usecols=[
            "river_name",
            "ridge_height",
            "ridge_width",
            "side",
            "slope",
            "corrected_discharge",
        ],
        artifact=FLANKS_ARTIFACT,
    )
    df = df[df["side"].isin([1, 2])].copy()
    df["geomorphic_group"] = df["river_name"].map(RIVER_GROUPS)
    df["source"] = "CS"
    df["slope_metric"] = df["slope"] if "slope" in df.columns else np.nan
    return df[
        [
            "river_name",
            "geomorphic_group",
            "ridge_height",
            "ridge_width",
            "corrected_discharge",
            "source",
            "slope_metric",
        ]
    ]


_G = 9.81  # m/s^2


def _plot_scaling_panel(
    ax,
    df_cs: pd.DataFrame,
    groups,
    colors,
    nbins: int,
    *,
    x_col: str = "ridge_width",
    y_col: str = "ridge_height",
    xlabel: str = r"Ridge Half-Width $W_{AR}$ (m)",
    ylabel: str = r"Ridge Height $H_{AR}$ (m)",
    var_prefix: str = "H_{AR}",
    width_prefix: str = "W_{AR}",
):
    """Plot one panel of the H~W scaling figure (binned medians + OLS fits)."""
    individual_fits = {}
    all_med_w = []

    for group in groups:
        gd = df_cs[df_cs["geomorphic_group"] == group]
        h_raw = gd[y_col].to_numpy(float)
        w_raw = gd[x_col].to_numpy(float)

        med_w, med_h, lo, hi, cnt, p16, p84 = compute_binned_medians_with_spread(
            w_raw, h_raw, nbins=nbins
        )
        if len(med_w) == 0:
            continue
        all_med_w.extend(med_w)

        y_err = [med_h - lo, hi - med_h]
        y_err = np.maximum(0.01, y_err)
        ax.errorbar(
            med_w,
            med_h,
            yerr=y_err,
            color=colors[group],
            ecolor="black",
            marker="o",
            linestyle="None",
            alpha=0.9,
            markersize=6,
            elinewidth=1.5,
            capsize=4,
            capthick=1.5,
            markeredgecolor="black",
            markeredgewidth=0.4,
            zorder=6,
        )

        if len(med_w) >= 2:
            params = calculate_scaling_parameters(
                med_h,
                med_w,
                weights=cnt,
                fit_type="WLS_Median",
            )
            if params and params["slope"] > 0:
                x_fit = np.logspace(
                    np.log10(med_w.min() * 0.8), np.log10(med_w.max() * 1.2), 100
                )
                ax.plot(
                    x_fit,
                    params["power_law"](x_fit),
                    ":",
                    color=colors[group],
                    lw=0.7,
                    zorder=4,
                )
                individual_fits[group] = params

    # Data-driven axis limits
    if all_med_w:
        data_w_min = min(all_med_w)
        data_w_max = max(all_med_w)
        log_pad = 0.15 * (np.log10(data_w_max) - np.log10(data_w_min))
        MIN_WIDTH = 10 ** (np.log10(data_w_min) - log_pad)
        MAX_WIDTH = 10 ** (np.log10(data_w_max) + log_pad)
    else:
        MIN_WIDTH = _FALLBACK_MIN_WIDTH
        MAX_WIDTH = _FALLBACK_MAX_WIDTH

    # Global WLS on binned medians
    global_raw = df_cs[(df_cs[y_col] > 0) & (df_cs[x_col] > 0)]
    med_w_all, med_h_all, _, _, cnt_all, _, _ = compute_binned_medians_with_spread(
        global_raw[x_col].to_numpy(float),
        global_raw[y_col].to_numpy(float),
        nbins=nbins,
    )
    ols_ok = False
    avg_slope = avg_intercept = 0.0
    slope_ci = (0.0, 0.0)
    if len(med_w_all) >= 2:
        ols_params = calculate_scaling_parameters(
            med_h_all,
            med_w_all,
            weights=cnt_all,
            fit_type="WLS_Median",
        )
        if ols_params and ols_params["slope"] > 0:
            avg_slope = ols_params["slope"]
            avg_intercept = ols_params["intercept"]
            avg_se = ols_params["std_err"]
            slope_ci = (avg_slope - 1.96 * avg_se, avg_slope + 1.96 * avg_se)
            ols_ok = True
            logger.info(
                "WLS %s~%s (global): slope=%.3f [%.3f, %.3f], R2=%.3f, n_bins=%d",
                y_col, x_col, avg_slope, slope_ci[0], slope_ci[1],
                ols_params["r_squared"], len(med_w_all),
            )

    if ols_ok:
        x_fit_all = np.logspace(np.log10(MIN_WIDTH), np.log10(MAX_WIDTH), 100)
        y_fit_all = 10.0 ** (avg_intercept + avg_slope * np.log10(x_fit_all))
        ax.plot(x_fit_all, y_fit_all, "-", color="black", lw=1.2, zorder=5)

        for slope_bound in slope_ci:
            y_ci = 10.0 ** (avg_intercept + slope_bound * np.log10(x_fit_all))
            ax.plot(x_fit_all, y_ci, "--", color="black", lw=0.6, zorder=4.5)

        raw_w = global_raw[x_col].to_numpy(float)
        raw_h = global_raw[y_col].to_numpy(float)
        rmask = (raw_w > 0) & (raw_h > 0) & np.isfinite(raw_w) & np.isfinite(raw_h)
        raw_w, raw_h = raw_w[rmask], raw_h[rmask]
        if len(raw_w) > 10:
            log_w = np.log10(np.maximum(raw_w, 1e-12))
            log_h = np.log10(np.maximum(raw_h, 1e-12))
            log_pred = avg_intercept + avg_slope * log_w
            resid = log_h - log_pred
            r16, r84 = np.percentile(resid, [16, 84])
            base = avg_intercept + avg_slope * np.log10(x_fit_all)
            ax.fill_between(
                x_fit_all,
                10.0 ** (base + r16),
                10.0 ** (base + r84),
                color="gray",
                alpha=0.12,
                linewidth=0.0,
                zorder=4.2,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, which="both", ls="-", alpha=0.2)
    ax.tick_params(axis="both", which="major", labelsize=7)
    ax.tick_params(axis="both", which="minor", labelsize=5)
    ax.set_xlim(MIN_WIDTH, MAX_WIDTH)

    # Legend
    from matplotlib.lines import Line2D

    handles = []
    for g in groups:
        handles.append(
            Line2D([0], [0], marker="o", ls="None", color=colors[g], label=g)
        )
    for g in groups:
        if g in individual_fits:
            p = individual_fits[g]
            a = 10.0 ** p["intercept"]
            handles.append(
                Line2D(
                    [0], [0], ls=":", color=colors[g], lw=0.7,
                    label=f"{g}: $\\alpha = {p['slope']:.2f}$",
                )
            )
    if ols_ok:
        oa = 10.0 ** avg_intercept
        handles.append(
            Line2D(
                [0], [0], ls="-", color="black", lw=1.2,
                label=f"WLS: $\\alpha = {avg_slope:.2f}$",
            )
        )

    ax.legend(
        handles=handles,
        fontsize=5.5,
        loc="upper left",
        frameon=True,
        framealpha=0.85,
        edgecolor="gray",
        borderpad=0.4,
        labelspacing=0.35,
    )


def make_figure(config: Optional[Dict[str, Any]] = None) -> Path:
    """Create the ridge scaling publication figure (2-panel).

    Panel A: dimensional H_AR vs W_AR.
    Panel B: nondimensional H*_AR vs W*_AR (Parker nondimensionalization).

    Returns the path to the saved PNG.
    """
    analysis_cfg = config.get("analysis", {}) if config else {}
    nbins = analysis_cfg.get("nbins", 15)
    output_dir = (
        Path(analysis_cfg.get("plots_dir", "output/figures"))
        if config
        else Path("output/figures")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    df = _load_data()
    if df.empty:
        logger.error("No data loaded for ridge scaling.")
        return output_dir / "ridge_scaling_relationship_CS_only.png"

    df_cs = df[df["source"] == "CS"].copy()
    groups = sorted([g for g in df_cs["geomorphic_group"].unique() if pd.notna(g)])
    colors = setting_colors()

    # Nondimensional columns: H* = g^(1/5) H / Q^(2/5), W* = g^(1/5) W / Q^(2/5)
    q_valid = (df_cs["corrected_discharge"] > 0) & np.isfinite(df_cs["corrected_discharge"])
    df_nd = df_cs[q_valid].copy()
    q25 = df_nd["corrected_discharge"].to_numpy(float) ** 0.4
    g15 = _G ** 0.2
    df_nd["H_star"] = g15 * df_nd["ridge_height"].to_numpy(float) / q25
    df_nd["W_star"] = g15 * df_nd["ridge_width"].to_numpy(float) / q25

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.5, 3.5))

    # Panel A: dimensional
    _plot_scaling_panel(
        ax_a, df_cs, groups, colors, nbins,
        x_col="ridge_width",
        y_col="ridge_height",
        xlabel=r"Ridge Half-Width $W_{AR}$ (m)",
        ylabel=r"Ridge Height $H_{AR}$ (m)",
        var_prefix="H_{AR}",
        width_prefix="W_{AR}",
    )
    ax_a.set_title("A", fontsize=12, fontweight="bold", loc="left")

    # Panel B: nondimensional — axis labels carry the definitions
    _plot_scaling_panel(
        ax_b, df_nd, groups, colors, nbins,
        x_col="W_star",
        y_col="H_star",
        xlabel=r"$W_{AR}^{\,*} = W_{AR}\,/\,(Q_M^{\,2}/g)^{1/5}$",
        ylabel=r"$H_{AR}^{\,*} = H_{AR}\,/\,(Q_M^{\,2}/g)^{1/5}$",
        var_prefix="H^*_{AR}",
        width_prefix="W^*_{AR}",
    )
    ax_b.set_title("B", fontsize=12, fontweight="bold", loc="left")

    fig.tight_layout(pad=0.4)
    out_path = output_dir / "ridge_scaling_relationship_CS_only.png"
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ridge scaling figure: %s", out_path)
    return out_path
