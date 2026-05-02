"""Figure 9: β–γ phase space with physical decomposition.

Four-panel figure (2×2):
  (a) Phase space with 1σ covariance ellipses and between-river regression
  (b) γ vs S_M — channel slope dominates γ variation between rivers
  (c) β vs H_AR — ridge height dominates β variation between rivers
  (d) S_AR vs S_M — ridge slopes and channel slopes are independent
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from utils.io import load_flanks
from utils.rivers import RIVER_GROUPS, setting_colors

logger = logging.getLogger(__name__)
FLANKS_ARTIFACT = "local_regeneration"

RIVER_DISPLAY = {
    "ANJOBONY": "Anjobony",
    "ARG_LAKE_2": "Río Utis",
    "B14_2": "Río Maniqui",
    "BEMARIVO": "Bemarivo",
    "COLOMBIA_2011_2": "Río Cauca",
    "LILONGWE": "Linthipe",
    "MANGOKY": "Mangoky",
    "MUSA": "Musa",
    "RUVU_2": "Ruvu",
    "TURKWEL": "Turkwel",
    "V7_2": "Río Ele",
    "V11_2": "Río Sarare",
    "VENEZ_2022_N": "Río Chama",
    "VENEZ_2023": "Río Zulia",
}

SETTING_MARKERS = {"Alluvial Plain": "o", "Fan": "s", "Delta": "^"}

MIN_FLANKS = 20



def _format_log_axes(ax):
    """Apply consistent tick formatting to log-scaled axes.

    Uses 10^n notation when the axis spans ≥1.5 decades.  For narrower
    ranges switches to scalar notation so tick labels actually appear.
    """
    for axis in (ax.xaxis, ax.yaxis):
        lo, hi = axis.get_view_interval()
        if lo <= 0:
            lo = 1e-20
        decades = np.log10(hi / lo)
        if decades >= 1.5:
            axis.set_major_formatter(mticker.LogFormatterMathtext())
        else:
            fmt = mticker.ScalarFormatter()
            fmt.set_scientific(True)
            fmt.set_powerlimits((-2, 2))
            axis.set_major_formatter(fmt)
            axis.set_major_locator(mticker.LogLocator(subs=(1, 2, 3, 5)))
        axis.set_minor_formatter(mticker.NullFormatter())
    # Move y-axis offset text (e.g. "1e-3") to the left so it doesn't
    # collide with panel labels
    ax.yaxis.get_offset_text().set_x(-0.15)


def _load_beta_gamma(df: pd.DataFrame) -> pd.DataFrame:
    """Extract per-flank β and γ based on the dominant-side column."""
    rows = []
    for _, r in df.iterrows():
        if pd.isna(r["side"]):
            continue
        s = int(r["side"])
        beta = r["superelevation1"] if s == 1 else r["superelevation2"]
        gamma = r["gamma1"] if s == 1 else r["gamma2"]
        if pd.notna(beta) and pd.notna(gamma) and beta > 0.01 and gamma > 0:
            # Ridge height above floodplain (for dominant side)
            r_elev = r["ridge1_elevation"] if s == 1 else r["ridge2_elevation"]
            fp_elev = r["floodplain1_elevation"] if s == 1 else r["floodplain2_elevation"]
            h_ridge = r_elev - fp_elev if pd.notna(r_elev) and pd.notna(fp_elev) else np.nan
            rows.append(
                {
                    "river_name": r["river_name"],
                    "beta": float(beta),
                    "gamma": float(gamma),
                    "dist_out": r["dist_out"],
                    "slope": r.get("slope", np.nan),
                    "H_ridge": h_ridge,
                    "depth": r.get("corrected_denominator", np.nan),
                }
            )
    return pd.DataFrame(rows)



def _compute_per_river_stats(bg: pd.DataFrame):
    """Compute per-river medians and detrended ρ."""
    river_info = []

    for rn in sorted(bg["river_name"].unique()):
        sub = bg[bg["river_name"] == rn].copy()
        if len(sub) < MIN_FLANKS:
            continue

        setting = RIVER_GROUPS.get(rn, "Alluvial Plain")
        marker = SETTING_MARKERS.get(setting, "o")
        lg = np.log10(sub["gamma"].values)
        lb = np.log10(sub["beta"].values)

        # Within-river OLS slope in log-log β vs γ
        wr_slope, _, _, _, _ = stats.linregress(lg, lb)

        med_ll = np.median(np.log10(sub["beta"].values * sub["gamma"].values))
        # Physical components for decomposition panels
        S_vals = sub["slope"].values
        S_AR_vals = sub["gamma"].values * sub["slope"].values
        H_vals = sub["H_ridge"].values
        depth_vals = sub["depth"].values
        med_S = np.nanmedian(S_vals)
        med_S_AR = np.nanmedian(S_AR_vals)
        med_H = np.nanmedian(H_vals)
        # IQR for error bars (in real space)
        q25_S, q75_S = np.nanpercentile(S_vals, [25, 75])
        q25_S_AR, q75_S_AR = np.nanpercentile(S_AR_vals, [25, 75])
        q25_H, q75_H = np.nanpercentile(H_vals, [25, 75])
        q25_gamma, q75_gamma = np.nanpercentile(sub["gamma"].values, [25, 75])
        q25_beta, q75_beta = np.nanpercentile(sub["beta"].values, [25, 75])
        river_info.append(
            {
                "river": rn,
                "setting": setting,
                "marker": marker,
                "n_flanks": len(sub),
                "med_log_beta": np.median(lb),
                "med_log_gamma": np.median(lg),
                "med_log_lambda": med_ll,
                "med_S": med_S,
                "med_S_AR": med_S_AR,
                "med_H_ridge": med_H,
                "iqr_S": (q25_S, q75_S),
                "iqr_S_AR": (q25_S_AR, q75_S_AR),
                "iqr_H_ridge": (q25_H, q75_H),
                "iqr_gamma": (q25_gamma, q75_gamma),
                "iqr_beta": (q25_beta, q75_beta),
                "lg_vals": lg,
                "lb_vals": lb,
                "wr_slope": wr_slope,
            }
        )

    return river_info


def _draw_ellipse_logscale(x_real, y_real, ax, n_std=1.0, **kwargs):
    """Draw a 1σ covariance ellipse on a log-scaled axis using real-valued data.

    Computes covariance in log10-space, then maps the ellipse vertices back to
    real space so it renders correctly on log-scaled axes.
    """
    if len(x_real) < 5:
        return None
    lx, ly = np.log10(x_real), np.log10(y_real)
    cov = np.cov(lx, ly)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1] + 1e-20)
    ell_rx = np.sqrt(1 + pearson)
    ell_ry = np.sqrt(1 - pearson)
    theta = np.linspace(0, 2 * np.pi, 100)
    # Unit ellipse rotated 45°
    ux = ell_rx * np.cos(theta)
    uy = ell_ry * np.sin(theta)
    rot = np.pi / 4
    rx = ux * np.cos(rot) - uy * np.sin(rot)
    ry = ux * np.sin(rot) + uy * np.cos(rot)
    # Scale and translate in log-space, then convert back
    sx = np.sqrt(cov[0, 0]) * n_std
    sy = np.sqrt(cov[1, 1]) * n_std
    mx, my = np.mean(lx), np.mean(ly)
    log_xs = rx * sx + mx
    log_ys = ry * sy + my
    ax.fill(10**log_xs, 10**log_ys, **kwargs)


def _load_is2_stats():
    """Load IS2-derived per-river β/γ stats from CSV."""
    path = Path("data/is2_beta_gamma_stats.csv")
    if not path.exists():
        logger.warning("IS2 stats not found: %s", path)
        return None
    return pd.read_csv(path)


def _overlay_is2(ax, is2_df, x_col, y_col, scols):
    """Overlay IS2-derived medians as open star markers on a log-scaled panel."""
    for _, row in is2_df.iterrows():
        rn = row["river"]
        setting = RIVER_GROUPS.get(rn, "Alluvial Plain")
        color = scols[setting]
        x, y = row[x_col], row[y_col]
        if np.isfinite(x) and np.isfinite(y) and x > 0 and y > 0:
            ax.scatter(
                x, y, marker="*", c=[color], s=140,
                edgecolor="k", linewidth=0.4, zorder=6, alpha=0.85,
            )


def _panel_phase_space(ax, bg, river_info, scols, gl_slope, gl_int, gl_p, n_pos_det=None,
                       is2_df=None):
    """Panel (a): β–γ phase space with ellipses and between-river regression."""
    ax.set_xscale("log")
    ax.set_yscale("log")

    # Background scatter (real values)
    ax.scatter(
        bg["gamma"],
        bg["beta"],
        c="silver",
        s=4,
        alpha=0.06,
        rasterized=True,
        zorder=0,
    )

    # Λ contours: Λ = γ·β → β = Λ/γ
    g_arr = np.logspace(-0.5, 2.2, 200)
    for lam_val in [0.5, 1, 2, 5, 10, 20]:
        b_arr = lam_val / g_arr
        lw = 1.5 if lam_val == 2 else 0.6
        alpha = 0.7 if lam_val == 2 else 0.35
        ax.plot(g_arr, b_arr, "-", color="grey", lw=lw, alpha=alpha, zorder=1)
        # Place labels: high Λ (10, 20) at bottom-right, others at top-left
        if lam_val >= 10:
            # Bottom-right: pick γ near right edge, β will be low
            label_g = lam_val / 0.07  # target β ≈ 0.07
            label_g = np.clip(label_g, 0.5, 80)
            label_b = lam_val / label_g
        else:
            # Top-left: pick β near top
            label_g = lam_val / 3.0
            label_g = np.clip(label_g, 0.5, 80)
            label_b = lam_val / label_g
        if 0.4 < label_g < 90 and 0.04 < label_b < 5:
            ax.text(
                label_g,
                label_b * 1.12,
                f"$\\Lambda$={lam_val:g}",
                fontsize=5.5,
                color="dimgrey",
                rotation=-45,
                ha="center",
                va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.15),
                zorder=1.5,
            )

    # Per-river ellipses, within-river regression segments, and medians
    for r in river_info:
        color = scols[r["setting"]]
        marker = r["marker"]

        _draw_ellipse_logscale(
            10 ** r["lg_vals"],
            10 ** r["lb_vals"],
            ax,
            n_std=1.0,
            facecolor=color,
            alpha=0.07,
            edgecolor=color,
            linewidth=1.2,
            zorder=2,
        )

        # Within-river OLS segment (±1σ from mean along γ axis, in log space)
        lg, lb = r["lg_vals"], r["lb_vals"]
        if len(lg) >= 10:
            wr_slope, wr_int, _, _, _ = stats.linregress(lg, lb)
            mg = np.mean(lg)
            sg = np.std(lg)
            seg_log_x = np.array([mg - sg, mg + sg])
            seg_log_y = wr_slope * seg_log_x + wr_int
            ax.plot(10**seg_log_x, 10**seg_log_y, color=color, lw=1.8, alpha=0.7,
                    zorder=3, solid_capstyle="round")

        med_g = 10 ** r["med_log_gamma"]
        med_b = 10 ** r["med_log_beta"]
        q25_g, q75_g = r["iqr_gamma"]
        q25_b, q75_b = r["iqr_beta"]
        ax.errorbar(
            med_g, med_b,
            xerr=[[med_g - q25_g], [q75_g - med_g]],
            yerr=[[med_b - q25_b], [q75_b - med_b]],
            fmt="none", ecolor=color, elinewidth=0.6, capsize=1.5, alpha=0.2, zorder=4,
        )
        ax.scatter(
            med_g, med_b,
            marker=marker, c=[color], s=60,
            edgecolor="k", linewidth=0.5, zorder=5,
        )

    # Avulsion site markers from ICESat-2 data
    if is2_df is not None:
        _overlay_is2(ax, is2_df, "med_gamma", "med_beta", scols)

    # Summary annotation
    n_total = len(river_info)
    n_pos_label = n_pos_det if n_pos_det is not None else n_total
    ax.text(
        0.03,
        0.03,
        f"Within rivers: {n_pos_label}/{n_total} positive co-variance",
        transform=ax.transAxes,
        fontsize=7,
        va="bottom",
        bbox=dict(facecolor="white", alpha=0.85, boxstyle="round,pad=0.3"),
    )

    # IS2 overlay (before legend so it appears in legend)
    if is2_df is not None:
        _overlay_is2(ax, is2_df, "med_gamma", "med_beta", scols)

    # Legend: color+shape = setting
    for s, m in SETTING_MARKERS.items():
        ax.scatter([], [], marker=m, c=[scols[s]], s=50, edgecolor="k", linewidth=0.5, label=s)
    if is2_df is not None:
        ax.scatter([], [], marker="*", c="grey", s=100, edgecolor="k",
                   linewidth=0.4, label="ICESat-2")
    ax.legend(fontsize=7, loc="upper right", ncol=2, framealpha=0.9)

    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"$\beta$")
    ax.set_xlim(10**(-0.5), 10**2.2)
    ax.set_ylim(10**(-1.5), 10**0.8)
    _format_log_axes(ax)
    ax.text(-0.01, 1.02, "(A)", transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="bottom")



def _scatter_with_regression(ax, x_log, y_log, labels, colors, markers, xlabel, ylabel,
                             panel_label, stat_loc="upper_left",
                             x_iqr=None, y_iqr=None,
                             is2_x=None, is2_y=None, is2_colors=None):
    """Helper: scatter on log-scaled axes (real values) with OLS fit in log-space.

    x_iqr, y_iqr: optional lists of (q25, q75) tuples in real space for error bars.
    """
    ax.set_xscale("log")
    ax.set_yscale("log")
    mask = np.isfinite(x_log) & np.isfinite(y_log)
    xm, ym = x_log[mask], y_log[mask]
    # Plot real values with IQR error bars
    for i, (xi, yi, lbl, col, mkr) in enumerate(zip(x_log, y_log, labels, colors, markers)):
        if np.isfinite(xi) and np.isfinite(yi):
            rx, ry = 10**xi, 10**yi
            # Error bars (IQR as asymmetric bars)
            xerr_lo = xerr_hi = yerr_lo = yerr_hi = None
            if x_iqr is not None:
                q25, q75 = x_iqr[i]
                xerr_lo = max(0.0, rx - q25)
                xerr_hi = max(0.0, q75 - rx)
            if y_iqr is not None:
                q25, q75 = y_iqr[i]
                yerr_lo = max(0.0, ry - q25)
                yerr_hi = max(0.0, q75 - ry)
            if xerr_lo is not None or yerr_lo is not None:
                ax.errorbar(
                    rx, ry,
                    xerr=[[xerr_lo], [xerr_hi]] if xerr_lo is not None else None,
                    yerr=[[yerr_lo], [yerr_hi]] if yerr_lo is not None else None,
                    fmt="none", ecolor=col, elinewidth=0.8, capsize=2, alpha=0.25, zorder=3,
                )
            ax.scatter(rx, ry, marker=mkr, c=[col], s=100, edgecolor="k",
                       linewidth=0.5, zorder=4)
    # Regression in log-space, plot in real space
    sl, inter, r, p, _ = stats.linregress(xm, ym)
    xfit_log = np.linspace(xm.min(), xm.max(), 50)
    yfit_log = sl * xfit_log + inter
    ax.plot(10**xfit_log, 10**yfit_log, "k--", alpha=0.6, lw=1.5, zorder=3)
    p_str = f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"
    if stat_loc == "lower_left":
        sx, sy, sva = 0.05, 0.05, "bottom"
    else:
        sx, sy, sva = 0.05, 0.95, "top"
    ax.text(sx, sy, f"r = {r:+.2f}\n{p_str}", transform=ax.transAxes,
            fontsize=10, va=sva,
            bbox=dict(facecolor="white", alpha=0.85, boxstyle="round,pad=0.3"))
    # Set limits based on data points + IQR extent with padding
    pad = 0.15  # in log-space decades
    x_lo, x_hi = xm.min(), xm.max()
    y_lo, y_hi = ym.min(), ym.max()
    if x_iqr is not None:
        valid_x_iqr = [iq for iq, m in zip(x_iqr, mask) if m]
        x_lo = min(x_lo, min(np.log10(iq[0]) for iq in valid_x_iqr if iq[0] > 0))
        x_hi = max(x_hi, max(np.log10(iq[1]) for iq in valid_x_iqr if iq[1] > 0))
    if y_iqr is not None:
        valid_y_iqr = [iq for iq, m in zip(y_iqr, mask) if m]
        y_lo = min(y_lo, min(np.log10(iq[0]) for iq in valid_y_iqr if iq[0] > 0))
        y_hi = max(y_hi, max(np.log10(iq[1]) for iq in valid_y_iqr if iq[1] > 0))
    # IS2 overlay — plot first so limits include them
    if is2_x is not None and is2_y is not None:
        for xi, yi, col in zip(is2_x, is2_y, is2_colors):
            if np.isfinite(xi) and np.isfinite(yi) and xi > 0 and yi > 0:
                ax.scatter(xi, yi, marker="*", c=[col], s=140,
                           edgecolor="k", linewidth=0.4, zorder=6, alpha=0.85)
                x_lo = min(x_lo, np.log10(xi))
                x_hi = max(x_hi, np.log10(xi))
                y_lo = min(y_lo, np.log10(yi))
                y_hi = max(y_hi, np.log10(yi))
    ax.set_xlim(10**(x_lo - pad), 10**(x_hi + pad))
    ax.set_ylim(10**(y_lo - pad), 10**(y_hi + pad))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.text(-0.01, 1.02, panel_label, transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="bottom")
    _format_log_axes(ax)
    ax.grid(True, alpha=0.2)


def _panel_gamma_vs_slope(ax, river_info, scols, is2_df=None):
    """Panel (b): γ vs channel slope — shows S dominates γ variation."""
    labels = [RIVER_DISPLAY.get(r["river"], r["river"]) for r in river_info]
    colors = [scols[r["setting"]] for r in river_info]
    markers = [r["marker"] for r in river_info]
    x = np.array([np.log10(r["med_S"]) for r in river_info])
    y = np.array([r["med_log_gamma"] for r in river_info])
    x_iqr = [r["iqr_S"] for r in river_info]
    y_iqr = [r["iqr_gamma"] for r in river_info]
    is2_x, is2_y, is2_c = None, None, None
    if is2_df is not None:
        is2_x = is2_df["med_S_M"].values
        is2_y = is2_df["med_gamma"].values
        is2_c = [scols[RIVER_GROUPS.get(r, "Alluvial Plain")] for r in is2_df["river"]]
    _scatter_with_regression(
        ax, x, y, labels, colors, markers,
        r"$S_M$", r"$\gamma$", "(B)",
        stat_loc="lower_left",
        x_iqr=x_iqr, y_iqr=y_iqr,
        is2_x=is2_x, is2_y=is2_y, is2_colors=is2_c,
    )


def _panel_sar_vs_slope(ax, river_info, scols, is2_df=None):
    """Panel (d): S_AR vs S — ridge slope and channel slope are independent."""
    labels = [RIVER_DISPLAY.get(r["river"], r["river"]) for r in river_info]
    colors = [scols[r["setting"]] for r in river_info]
    markers = [r["marker"] for r in river_info]
    x = np.array([np.log10(r["med_S_AR"]) for r in river_info])
    y = np.array([np.log10(r["med_S"]) for r in river_info])
    x_iqr = [r["iqr_S_AR"] for r in river_info]
    y_iqr = [r["iqr_S"] for r in river_info]
    is2_x, is2_y, is2_c = None, None, None
    if is2_df is not None:
        is2_x = is2_df["med_S_AR"].values
        is2_y = is2_df["med_S_M"].values
        is2_c = [scols[RIVER_GROUPS.get(r, "Alluvial Plain")] for r in is2_df["river"]]
    _scatter_with_regression(
        ax, x, y, labels, colors, markers,
        r"$S_{AR}$", r"$S_M$", "(D)",
        x_iqr=x_iqr, y_iqr=y_iqr,
        is2_x=is2_x, is2_y=is2_y, is2_colors=is2_c,
    )


def _panel_beta_vs_ridge_height(ax, river_info, scols, is2_df=None):
    """Panel (c): β vs ridge height — shows H_ridge dominates β variation."""
    labels = [RIVER_DISPLAY.get(r["river"], r["river"]) for r in river_info]
    colors = [scols[r["setting"]] for r in river_info]
    markers = [r["marker"] for r in river_info]
    x = np.array([np.log10(r["med_H_ridge"]) for r in river_info])
    y = np.array([r["med_log_beta"] for r in river_info])
    x_iqr = [r["iqr_H_ridge"] for r in river_info]
    y_iqr = [r["iqr_beta"] for r in river_info]
    is2_x, is2_y, is2_c = None, None, None
    if is2_df is not None:
        is2_x = is2_df["med_H_AR"].values
        is2_y = is2_df["med_beta"].values
        is2_c = [scols[RIVER_GROUPS.get(r, "Alluvial Plain")] for r in is2_df["river"]]
    _scatter_with_regression(
        ax, x, y, labels, colors, markers,
        r"$H_{AR}$ [m]", r"$\beta$", "(C)",
        x_iqr=x_iqr, y_iqr=y_iqr,
        is2_x=is2_x, is2_y=is2_y, is2_colors=is2_c,
    )


def make_figure(config: Optional[Dict[str, Any]] = None) -> Path:
    """Create the 3×2 β–γ phase space + decomposition figure (Figure 9)."""
    output_dir = (
        Path(config.get("analysis", {}).get("plots_dir", "output/figures"))
        if config
        else Path("output/figures")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "Figure9_beta_gamma_phase.png"

    df = load_flanks(
        usecols=[
            "river_name",
            "side",
            "superelevation1",
            "superelevation2",
            "gamma1",
            "gamma2",
            "dist_out",
            "width",
            "slope",
            "ridge1_elevation",
            "ridge2_elevation",
            "floodplain1_elevation",
            "floodplain2_elevation",
            "corrected_denominator",
        ],
        artifact=FLANKS_ARTIFACT,
    )
    # Restrict to the original 14 river systems
    df = df[df["river_name"].isin(RIVER_DISPLAY.keys())]

    bg = _load_beta_gamma(df)
    if bg.empty:
        logger.warning("No valid beta-gamma data.")
        return out_path

    bg["log_beta"] = np.log10(bg["beta"])
    bg["log_gamma"] = np.log10(bg["gamma"])

    scols = setting_colors()
    river_info = _compute_per_river_stats(bg)

    # Between-river WLS regression through medians, weighted by √n
    med_lg = np.array([r["med_log_gamma"] for r in river_info])
    med_lb = np.array([r["med_log_beta"] for r in river_info])
    wls_weights = np.sqrt(np.array([r["n_flanks"] for r in river_info], dtype=float))
    X_wls = sm.add_constant(med_lg)
    wls_model = sm.WLS(med_lb, X_wls, weights=wls_weights).fit()
    gl_int, gl_slope = wls_model.params
    gl_p = wls_model.pvalues[1]

    logger.info(
        "Between-river WLS regression: slope=%.3f, p=%.3f", gl_slope, gl_p
    )
    n_pos = sum(1 for r in river_info if r["wr_slope"] > 0)
    logger.info("Within-river positive OLS slope: %d/%d", n_pos, len(river_info))

    # Build 2×2 figure
    plt.rcParams["font.family"] = "Helvetica"
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.5))
    ax_phase = axes[0, 0]
    ax_gamma_s = axes[0, 1]
    ax_beta_h = axes[1, 0]
    ax_sar_s = axes[1, 1]
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.08, top=0.95, wspace=0.25, hspace=0.35)

    is2_df = _load_is2_stats()

    _panel_phase_space(ax_phase, bg, river_info, scols, gl_slope, gl_int, gl_p, n_pos,
                       is2_df=is2_df)
    _panel_gamma_vs_slope(ax_gamma_s, river_info, scols, is2_df=is2_df)
    _panel_beta_vs_ridge_height(ax_beta_h, river_info, scols, is2_df=is2_df)
    _panel_sar_vs_slope(ax_sar_s, river_info, scols, is2_df=is2_df)

    fig.savefig(str(out_path), dpi=300)
    fig.savefig(str(out_path.with_suffix(".pdf")))
    plt.close(fig)
    logger.info("Saved Figure 9: %s", out_path)
    return out_path


if __name__ == "__main__":
    # Usage: cd <project_root> && python -m analysis.beta_gamma_phase
    import sys

    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    path = make_figure()
    print(f"Saved: {path}")
