"""Supplementary figure: SWOT slope & WSE processing quality assessment.

Layout: 2 rows
  Top row (3 panels): Slope processing for 3 representative rivers
  Bottom row (3 panels): Slope agreement scatter, WSE agreement scatter, lambda sensitivity

Usage:
    $(pyenv which python) analysis/slope_wse_supplement.py
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import CubicSpline

from utils.provenance import resolve_flanks_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
FLANKS_PATH = str(resolve_flanks_path())
OUT_DIR = os.path.join(ROOT, "output", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

EPSILON = 1e-10
AB_THRESHOLD = 1.5
MIN_SE = 0.01

# Display names for rivers
RIVER_DISPLAY = {
    "COLOMBIA_2011_2": "Rio Cauca",
    "V7_2": "Rio Ele",
    "V11_2": "Rio Sarare",
    "MANGOKY": "Mangoky",
    "ARG_LAKE_2": "Rio Utis",
    "VENEZ_2023": "Rio Zulia",
}

# Settings for rivers (for coloring)
RIVER_SETTING = {
    "ANJOBONY": "Fan", "ARG_LAKE_2": "Alluvial Plain",
    "BEMARIVO": "Fan", "COLOMBIA_2011_2": "Alluvial Plain",
    "LILONGWE": "Delta", "MANGOKY": "Fan",
    "MUSA": "Delta", "B14_2": "Alluvial Plain",
    "TURKWEL": "Alluvial Plain", "V11_2": "Alluvial Plain",
    "V7_2": "Alluvial Plain", "VENEZ_2022_N": "Alluvial Plain",
    "VENEZ_2023": "Alluvial Plain", "RUVU_2": "Alluvial Plain",
}
SETTING_COLORS = {"Fan": "#e41a1c", "Alluvial Plain": "#377eb8", "Delta": "#4daf4a"}


def load_node_csvs() -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "*_final_results.csv"))):
        df = pd.read_csv(f)
        river = os.path.basename(f).replace("_final_results.csv", "")
        df["river"] = river
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _dem_slope_per_reach(df: pd.DataFrame) -> dict:
    dem_slopes = {}
    for reach_id, grp in df.groupby("reach_id"):
        if len(grp) < 2:
            continue
        d = grp["dist_out"].values
        if np.ptp(d) == 0:
            continue
        slopes = []
        for col_pair in [
            ("ridge1_elevation", "ridge2_elevation"),
            ("floodplain1_elevation", "floodplain2_elevation"),
        ]:
            elev = grp[list(col_pair)].mean(axis=1, skipna=True)
            valid = elev.notna() & np.isfinite(elev)
            if valid.sum() < 2:
                continue
            coeffs = np.polyfit(d[valid], elev.values[valid], 1)
            if abs(coeffs[0]) > 0:
                slopes.append(abs(coeffs[0]))
        if "channel_elevation" in grp.columns:
            ch = grp["channel_elevation"]
            valid = ch.notna() & np.isfinite(ch)
            if valid.sum() >= 2:
                coeffs = np.polyfit(d[valid], ch.values[valid], 1)
                if abs(coeffs[0]) > 0:
                    slopes.append(abs(coeffs[0]))
        if slopes:
            dem_slopes[int(reach_id)] = np.median(slopes)
    return dem_slopes


def recompute_lambda_is2(flanks: pd.DataFrame) -> np.ndarray:
    mean_ridge = flanks[["ridge1_elevation", "ridge2_elevation"]].mean(
        axis=1, skipna=True
    )
    A_is2 = mean_ridge.values - flanks["wse_is2"].values
    B_val = flanks["XGB_depth"].values
    a_b = A_is2 / (B_val + EPSILON)
    conditions = [A_is2 <= B_val, a_b < AB_THRESHOLD, a_b >= AB_THRESHOLD]
    choices = [B_val, A_is2, A_is2 + B_val]
    h_m = np.select(conditions, choices, default=np.nan)
    se1 = np.maximum(
        (flanks["ridge1_elevation"].values - flanks["floodplain1_elevation"].values)
        / (h_m + EPSILON), MIN_SE,
    )
    se2 = np.maximum(
        (flanks["ridge2_elevation"].values - flanks["floodplain2_elevation"].values)
        / (h_m + EPSILON), MIN_SE,
    )
    se2_na = np.isnan(se2) | flanks["ridge2_elevation"].isna().values
    se_mean = np.where(se2_na, se1, (se1 + se2) / 2.0)
    return flanks["gamma_mean"].values * se_mean


# ── Top row: slope profiles for 3 rivers ──────────────────────────────────


def panel_slope_profile(ax, nodes: pd.DataFrame, river: str, label: str):
    """Slope profile for a single river."""
    riv = nodes[nodes["river"] == river].copy()
    if riv.empty:
        ax.text(0.5, 0.5, f"{river} not found", transform=ax.transAxes, ha="center")
        return

    riv = riv.sort_values("dist_out")
    dist_km = riv["dist_out"].values / 1000

    dem_slopes = _dem_slope_per_reach(riv)
    reach_centroids = riv.groupby("reach_id")["dist_out"].median()

    swot_reaches = (
        riv[riv["slope_source"] == "swot_spline"]
        .groupby("reach_id")["slope"]
        .median()
    )
    dem_reaches = {
        rid: s for rid, s in dem_slopes.items() if rid in reach_centroids.index
    }

    # DEM slopes
    dem_x = [reach_centroids.get(r, 0) / 1000 for r in dem_reaches]
    dem_y = list(dem_reaches.values())
    ax.scatter(
        dem_x, dem_y, marker="D", c="#66c2a5", edgecolors="k", linewidths=0.3,
        s=35, zorder=3, label=r"$S_\mathrm{DEM}$",
    )

    # SWOT slopes
    swot_x = [reach_centroids.get(r, 0) / 1000 for r in swot_reaches.index]
    swot_y = swot_reaches.values
    ax.scatter(
        swot_x, swot_y, marker="o", c="#fc8d62", edgecolors="k", linewidths=0.3,
        s=45, zorder=4, label=r"$S_\mathrm{obs}$",
    )

    # Reconstruct the cubic spline from reach-level medians (matches pipeline)
    reach_medians = riv.groupby("reach_id")["slope"].median()
    reach_cents = riv.groupby("reach_id")["dist_out"].median()
    valid_reaches = reach_medians.index.intersection(reach_cents.index)
    rc = reach_cents.loc[valid_reaches].values
    rs = reach_medians.loc[valid_reaches].values
    order = np.argsort(rc)
    rc, rs = rc[order], rs[order]
    log_rs = np.log10(np.maximum(rs, 1e-10))
    d_fine = np.linspace(dist_km.min() * 1000, dist_km.max() * 1000, 500)
    if len(rc) >= 4:
        cs = CubicSpline(rc, log_rs, bc_type="natural")
        spline_slope = 10.0 ** cs(d_fine)
    elif len(rc) >= 2:
        spline_slope = 10.0 ** np.interp(d_fine, rc, log_rs)
    else:
        spline_slope = np.full_like(d_fine, rs[0] if len(rs) else 1e-4)

    ax.plot(
        d_fine / 1000, spline_slope,
        color="#4575b4", linewidth=2.0, zorder=5, label=r"Spline $S_M$",
    )

    ax.set_yscale("log")
    ax.set_xlabel("Distance from outlet (km)", fontsize=10)
    ax.set_ylabel(r"$S_M$ (m/m)", fontsize=10)
    ax.legend(fontsize=7, loc="best", framealpha=0.9)

    display = RIVER_DISPLAY.get(river, river)
    setting = RIVER_SETTING.get(river, "")
    ax.set_title(f"{label}  {display} ({setting})", fontsize=10,
                 fontweight="bold", loc="left")
    ax.invert_xaxis()
    ax.tick_params(labelsize=9)


# ── Bottom row panels ─────────────────────────────────────────────────────


def panel_slope_scatter(ax, nodes: pd.DataFrame):
    dem_slopes_all = _dem_slope_per_reach(nodes)
    swot_df = (
        nodes[nodes["slope_source"] == "swot_spline"]
        .groupby("reach_id")["slope"]
        .median()
    )

    common = sorted(set(dem_slopes_all.keys()) & set(swot_df.index))
    dem_arr = np.array([dem_slopes_all[r] for r in common])
    swot_arr = np.array([swot_df[r] for r in common])
    valid = (dem_arr > 0) & (swot_arr > 0)
    dem_arr, swot_arr = dem_arr[valid], swot_arr[valid]

    # Color by setting (get reach→river→setting mapping)
    reach_to_river = (
        nodes.drop_duplicates("reach_id").set_index("reach_id")["river"].to_dict()
    )
    common_valid = [c for c, v in zip(common, valid.tolist()) if v]
    colors = [
        SETTING_COLORS.get(RIVER_SETTING.get(reach_to_river.get(r, ""), ""), "#888")
        for r in common_valid
    ]

    ax.scatter(dem_arr, swot_arr, s=25, alpha=0.7, c=colors, edgecolors="k",
               linewidths=0.2)

    lims = [max(min(dem_arr.min(), swot_arr.min()), 1e-6),
            max(dem_arr.max(), swot_arr.max())]
    ax.plot(lims, lims, "k--", linewidth=0.8, alpha=0.5)

    # 3x bounds
    ax.fill_between(lims, [l * 0.33 for l in lims], [l * 3.0 for l in lims],
                     alpha=0.06, color="gray")

    log_dem, log_swot = np.log10(dem_arr), np.log10(swot_arr)
    r_val, _ = stats.pearsonr(log_dem, log_swot)
    within_3x = np.sum((swot_arr / dem_arr >= 0.33) & (swot_arr / dem_arr <= 3.0))
    pct_3x = 100 * within_3x / len(dem_arr)

    ax.text(
        0.05, 0.95,
        f"$n$ = {len(dem_arr)} reaches\n$r$ = {r_val:.2f}\n{pct_3x:.0f}% within 3\u00d7",
        transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9),
    )

    # Setting legend
    for setting, color in SETTING_COLORS.items():
        ax.scatter([], [], s=25, c=color, edgecolors="k", linewidths=0.2, label=setting)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"FABDEM $S_\mathrm{DEM}$ (m/m)", fontsize=10)
    ax.set_ylabel(r"SWOT $S_\mathrm{obs}$ (m/m)", fontsize=10)
    ax.set_title("(D)  Slope source agreement", fontsize=10, fontweight="bold",
                 loc="left")
    ax.tick_params(labelsize=9)


def panel_wse_scatter(ax, nodes: pd.DataFrame):
    has_both = (
        nodes["wse_is2"].notna()
        & nodes["interpolated_wse"].notna()
        & (nodes["wse_source"] == "swot_node")
    )
    sub = nodes[has_both]
    is2 = sub["wse_is2"].values
    swot = sub["interpolated_wse"].values
    valid = np.isfinite(is2) & np.isfinite(swot)
    is2, swot = is2[valid], swot[valid]

    # Color by river setting
    rivers_arr = sub["river"].values[valid]
    colors = [
        SETTING_COLORS.get(RIVER_SETTING.get(r, ""), "#888") for r in rivers_arr
    ]

    ax.scatter(is2, swot, s=3, alpha=0.2, c=colors, edgecolors="none", rasterized=True)

    lims = [min(is2.min(), swot.min()), max(is2.max(), swot.max())]
    ax.plot(lims, lims, "k--", linewidth=0.8, alpha=0.5)

    diff = swot - is2
    bias = np.median(diff)
    nmad = 1.4826 * np.median(np.abs(diff - bias))
    r_val, _ = stats.pearsonr(is2, swot)

    ax.text(
        0.05, 0.95,
        f"$n$ = {len(is2):,} nodes\nbias = {bias:.2f} m\n"
        f"NMAD = {nmad:.2f} m\n$r$ = {r_val:.4f}",
        transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9),
    )

    ax.set_xlabel("ICESat-2 WSE (m)", fontsize=10)
    ax.set_ylabel("SWOT WSE (m)", fontsize=10)
    ax.set_title("(E)  WSE source agreement", fontsize=10, fontweight="bold",
                 loc="left")
    ax.tick_params(labelsize=9)


def panel_lambda_sensitivity(ax, flanks: pd.DataFrame):
    lambda_is2 = recompute_lambda_is2(flanks)
    has_is2 = flanks["wse_is2"].notna()
    valid = (
        has_is2
        & np.isfinite(flanks["lambda"])
        & np.isfinite(lambda_is2)
        & (flanks["lambda"] > 0)
        & (lambda_is2 > 0)
    )

    current = flanks.loc[valid, "lambda"].values
    is2_only = lambda_is2[valid]

    # Color by setting
    rivers = flanks.loc[valid, "river_name"].values
    colors = [
        SETTING_COLORS.get(RIVER_SETTING.get(r, ""), "#888") for r in rivers
    ]

    ax.scatter(is2_only, current, s=5, alpha=0.2, c=colors, edgecolors="none",
               rasterized=True)

    lims = [0.005, max(current.max(), is2_only.max()) * 1.2]
    ax.plot(lims, lims, "k--", linewidth=0.8, alpha=0.5)

    r_val, _ = stats.pearsonr(np.log10(current), np.log10(is2_only))
    ratio = current / is2_only
    med_ratio = np.median(ratio)

    ax.text(
        0.05, 0.95,
        f"$n$ = {len(current):,} flanks\nmedian ratio = {med_ratio:.3f}\n"
        f"$r$(log) = {r_val:.4f}",
        transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9),
    )

    ax.axhline(2.0, color="#d62728", linewidth=0.8, alpha=0.4, linestyle=":")
    ax.axvline(2.0, color="#d62728", linewidth=0.8, alpha=0.4, linestyle=":")
    ax.text(2.2, lims[0] * 2, r"$\Lambda=2$", fontsize=8, color="#d62728", alpha=0.7)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Lambda$ (ICESat-2 only WSE)", fontsize=10)
    ax.set_ylabel(r"$\Lambda$ (SWOT-integrated)", fontsize=10)
    ax.set_title(r"(F)  $\Lambda$ sensitivity to WSE source", fontsize=10,
                 fontweight="bold", loc="left")
    ax.tick_params(labelsize=9)


# ── Main ───────────────────────────────────────────────────────────────────


def make_figure():
    print("Loading per-node CSVs...")
    nodes = load_node_csvs()
    print(f"  {len(nodes)} rows from {nodes['river'].nunique()} rivers")

    print("Loading flanks...")
    flanks = pd.read_csv(FLANKS_PATH, low_memory=False)
    print(f"  {len(flanks)} flanks from {flanks['river_name'].nunique()} rivers")

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.32,
                          left=0.06, right=0.97, top=0.95, bottom=0.07)

    # Top row: 3 slope profiles
    rivers = ["COLOMBIA_2011_2", "V7_2", "MANGOKY"]
    labels = ["(A)", "(B)", "(C)"]
    for i, (river, label) in enumerate(zip(rivers, labels)):
        ax = fig.add_subplot(gs[0, i])
        print(f"Panel {label}: {river}...")
        panel_slope_profile(ax, nodes, river, label)

    # Bottom row: scatter plots
    ax_d = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])
    ax_f = fig.add_subplot(gs[1, 2])

    print("Panel D: slope scatter...")
    panel_slope_scatter(ax_d, nodes)

    print("Panel E: WSE scatter...")
    panel_wse_scatter(ax_e, nodes)

    print("Panel F: lambda sensitivity...")
    panel_lambda_sensitivity(ax_f, flanks)

    out_png = os.path.join(OUT_DIR, "FigureS1.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    plt.close(fig)
    return [out_png]


if __name__ == "__main__":
    make_figure()
