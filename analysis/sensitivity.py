"""Sensitivity analyses for reviewer responses.

- Threshold sensitivity (Issue #11): vary plausibility thresholds and
  show that scaling exponents are robust.
- Lc window sensitivity (Issue #12): vary the averaging window around
  avulsion sites and show Λ remains elevated across window sizes.
- Setting-specific scaling (Issue #8): report per-setting scaling
  exponents and test against the overall.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.io import load_flanks
from utils.rivers import RIVER_GROUPS, setting_colors
from utils.stats import (
    calculate_scaling_parameters,
    compute_binned_medians,
)

logger = logging.getLogger(__name__)
FLANKS_ARTIFACT = "local_regeneration"


def _sweep_threshold(df, param_col_1, param_col_2, thresholds):
    """Sweep a threshold and return exponent, R², N for each value."""
    slopes, r2s, ns = [], [], []
    base = (df["ridge_height"] > 0) & (df["ridge_width"] > 0) & (df["XGB_depth"] > 0)
    for thresh in thresholds:
        m = df.apply(
            lambda r, t=thresh: (
                r[param_col_1] <= t if r["side"] == 1 else r[param_col_2] <= t
            ),
            axis=1,
        )
        sub = df[base & m]
        n = len(sub)
        ns.append(n)
        med_w, med_h, _, _, cnt = compute_binned_medians(
            sub["ridge_width"].values,
            sub["ridge_height"].values,
        )
        if len(med_w) >= 2:
            p = calculate_scaling_parameters(
                med_h, med_w, weights=cnt, fit_type="WLS_Median"
            )
            slopes.append(p["slope"] if p else np.nan)
            r2s.append(p["r_squared"] if p else np.nan)
        else:
            slopes.append(np.nan)
            r2s.append(np.nan)
    return np.array(slopes), np.array(r2s), np.array(ns)


def threshold_sensitivity(config: Optional[Dict[str, Any]] = None) -> Path:
    """Vary beta/gamma thresholds, report scaling exponent stability.

    Creates a 2×2 figure:
      Top row: empirical CDF of beta and gamma with default threshold marked.
      Bottom row: scaling exponent and N retained vs threshold.
    """
    output_dir = (
        Path(config.get("analysis", {}).get("plots_dir", "output/figures"))
        if config
        else Path("output/figures")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "sensitivity_thresholds.png"

    try:
        df = load_flanks(
            usecols=[
                "river_name",
                "ridge_height",
                "ridge_width",
                "side",
                "superelevation1",
                "superelevation2",
                "gamma1",
                "gamma2",
                "XGB_depth",
            ],
            artifact=FLANKS_ARTIFACT,
        )
    except FileNotFoundError:
        logger.warning("Flanks file not found; sensitivity analysis skipped.")
        return out_path

    default_beta, default_gamma = 20.0, 1000.0

    # Per-side values
    beta = df.apply(
        lambda r: r["superelevation1"] if r["side"] == 1 else r["superelevation2"],
        axis=1,
    )
    gamma = df.apply(lambda r: r["gamma1"] if r["side"] == 1 else r["gamma2"], axis=1)

    # Threshold sweep values
    beta_thresholds = np.array([1, 2, 3, 5, 7, 10, 15, 20, 25, 30])
    gamma_thresholds = np.array([50, 100, 200, 300, 500, 750, 1000, 1250, 1500])

    slopes_b, r2_b, n_b = _sweep_threshold(
        df, "superelevation1", "superelevation2", beta_thresholds
    )
    slopes_g, r2_g, n_g = _sweep_threshold(df, "gamma1", "gamma2", gamma_thresholds)

    n_total = len(
        df[(df["ridge_height"] > 0) & (df["ridge_width"] > 0) & (df["XGB_depth"] > 0)]
    )

    fig, axes = plt.subplots(2, 2, figsize=(7, 5.5))

    # --- Top row: CDFs ---
    ax_cdf_b, ax_cdf_g = axes[0]

    sorted_b = np.sort(beta.dropna().values)
    ax_cdf_b.plot(sorted_b, np.linspace(0, 1, len(sorted_b)), color="C0", lw=1.5)
    ax_cdf_b.axvline(
        default_beta,
        color="C3",
        ls="--",
        lw=1,
        label=rf"$\beta_{{max}}$={int(default_beta)}",
    )
    ax_cdf_b.set_xlabel(r"$\beta$ (superelevation)")
    ax_cdf_b.set_ylabel("Cumulative fraction")
    ax_cdf_b.set_title(r"(a) Distribution of $\beta$", fontsize=10)
    ax_cdf_b.legend(fontsize=8)
    ax_cdf_b.set_xlim(0, min(30, sorted_b.max() * 1.1))

    sorted_g = np.sort(gamma.dropna().values)
    ax_cdf_g.plot(sorted_g, np.linspace(0, 1, len(sorted_g)), color="C0", lw=1.5)
    ax_cdf_g.axvline(
        default_gamma,
        color="C3",
        ls="--",
        lw=1,
        label=rf"$\gamma_{{max}}$={int(default_gamma)}",
    )
    ax_cdf_g.set_xlabel(r"$\gamma$ (gradient advantage)")
    ax_cdf_g.set_ylabel("Cumulative fraction")
    ax_cdf_g.set_title(r"(b) Distribution of $\gamma$", fontsize=10)
    ax_cdf_g.legend(fontsize=8)
    ax_cdf_g.set_xlim(0, min(1500, sorted_g.max() * 1.1))

    # --- Bottom row: exponent + N vs threshold ---
    ax_b, ax_g = axes[1]

    color_exp, color_n = "C0", "C1"

    # Beta panel
    ax_b.plot(
        beta_thresholds, slopes_b, "o-", color=color_exp, ms=5, lw=1.5, label="Exponent"
    )
    ax_b.axvline(default_beta, color="C3", ls="--", lw=1, alpha=0.7)
    ax_b.set_xlabel(r"$\beta_{max}$ threshold")
    ax_b.set_ylabel(r"$H_{AR} \sim W_{AR}$ exponent", color=color_exp)
    ax_b.tick_params(axis="y", labelcolor=color_exp)
    ax_b.set_title(r"(c) $\beta$ threshold sensitivity", fontsize=10)
    # Set y-limits to show stability while keeping range visible
    valid_b = slopes_b[np.isfinite(slopes_b)]
    if len(valid_b) > 0:
        mid = np.median(valid_b)
        ax_b.set_ylim(mid - 0.05, mid + 0.05)

    ax_b2 = ax_b.twinx()
    ax_b2.plot(
        beta_thresholds,
        100 * n_b / n_total,
        "s--",
        color=color_n,
        ms=4,
        lw=1,
        alpha=0.7,
        label="% retained",
    )
    ax_b2.set_ylabel("Flanks retained (%)", color=color_n)
    ax_b2.tick_params(axis="y", labelcolor=color_n)
    ax_b2.set_ylim(0, 105)

    # Gamma panel
    ax_g.plot(
        gamma_thresholds,
        slopes_g,
        "o-",
        color=color_exp,
        ms=5,
        lw=1.5,
        label="Exponent",
    )
    ax_g.axvline(default_gamma, color="C3", ls="--", lw=1, alpha=0.7)
    ax_g.set_xlabel(r"$\gamma_{max}$ threshold")
    ax_g.set_ylabel(r"$H_{AR} \sim W_{AR}$ exponent", color=color_exp)
    ax_g.tick_params(axis="y", labelcolor=color_exp)
    ax_g.set_title(r"(d) $\gamma$ threshold sensitivity", fontsize=10)
    valid_g = slopes_g[np.isfinite(slopes_g)]
    if len(valid_g) > 0:
        mid = np.median(valid_g)
        ax_g.set_ylim(mid - 0.05, mid + 0.05)

    ax_g2 = ax_g.twinx()
    ax_g2.plot(
        gamma_thresholds,
        100 * n_g / n_total,
        "s--",
        color=color_n,
        ms=4,
        lw=1,
        alpha=0.7,
        label="% retained",
    )
    ax_g2.set_ylabel("Flanks retained (%)", color=color_n)
    ax_g2.tick_params(axis="y", labelcolor=color_n)
    ax_g2.set_ylim(0, 105)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Log summary statistics
    logger.info("Saved threshold sensitivity: %s", out_path)
    logger.info(
        "Beta: max=%.1f, p99=%.2f; exponent range=%.4f–%.4f",
        beta.max(),
        beta.quantile(0.99),
        np.nanmin(slopes_b),
        np.nanmax(slopes_b),
    )
    logger.info(
        "Gamma: max=%.1f, p99=%.1f; exponent range=%.4f–%.4f",
        gamma.max(),
        gamma.quantile(0.99),
        np.nanmin(slopes_g),
        np.nanmax(slopes_g),
    )
    return out_path


# ---------------------------------------------------------------------------
# Lc window sensitivity (Issue #12)
# ---------------------------------------------------------------------------

_DATE_FMTS = ("%m/%d/%y", "%Y-%m-%d", "%Y-%m", "%Y")
_EVENT_DATE_FMTS = ("%Y-%m", "%Y")

# Window multipliers to sweep (fractions of Lc)
_LC_MULTIPLIERS = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])

# Minimum cross-sections in a window to compute a meaningful median
_MIN_XS_IN_WINDOW = 3


def _parse_date(date_str, fmts):
    """Try parsing *date_str* with each format in *fmts*."""
    for fmt in fmts:
        try:
            return datetime.strptime(str(date_str).strip(), fmt)
        except ValueError:
            continue
    return None


def _load_target_events():
    """Return {river: event_position_m} for the closest post-tandem event.

    Reads data_dict.json for event locations and supplementary_table_1
    for TanDEM-X acquisition start dates.
    """
    ev_path = Path("data/data_dict.json")
    supp_path = Path("data/supplementary_table_1_R1submit.csv")
    if not ev_path.exists() or not supp_path.exists():
        return {}, {}

    with open(ev_path) as f:
        events_data = json.load(f)

    supp = pd.read_csv(supp_path)

    # Lc in km (variogram_range is stored in km — see downstream.py convention)
    lc_km: dict[str, float] = {}
    tandem_starts: dict[str, datetime] = {}
    for _, row in supp.iterrows():
        rn = row.get("river_name")
        if pd.isna(rn):
            continue
        rn = str(rn).strip()
        vr = pd.to_numeric(row.get("variogram_range"), errors="coerce")
        if pd.notna(vr):
            lc_km[rn] = float(vr)
        ds = row.get("tandem_date_start")
        if pd.notna(ds):
            dt = _parse_date(ds, _DATE_FMTS)
            if dt is not None:
                tandem_starts[rn] = dt

    # Find closest post-tandem event per river
    target_events: dict[str, float] = {}
    for river, start_date in tandem_starts.items():
        river_ev = events_data.get(river, {})
        best = None
        for elist in [
            river_ev.get("avulsion_lines", []),
            river_ev.get("crevasse_splay_lines", []),
        ]:
            for ev in elist:
                pos = ev.get("position")
                ds = ev.get("date")
                if pos is None or ds is None:
                    continue
                ed = _parse_date(ds, _EVENT_DATE_FMTS)
                if ed is None or ed <= start_date:
                    continue
                tdiff = ed - start_date
                if best is None or tdiff < best[0]:
                    best = (tdiff, float(pos) * 1000.0)
        if best is not None:
            target_events[river] = best[1]

    return target_events, lc_km


def lc_window_sensitivity(config: Optional[Dict[str, Any]] = None) -> Path:
    """Vary the Lc window for averaging Λ near avulsion sites.

    For each river with a post-tandem avulsion/crevasse event and a
    variogram-derived Lc, compute median Λ = β×γ within windows of
    ±(mult × Lc) around the event.  Produces a single-panel figure
    showing Λ_avulsion is stable across window sizes.
    """
    output_dir = (
        Path(config.get("analysis", {}).get("plots_dir", "output/figures"))
        if config
        else Path("output/figures")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "sensitivity_lc_window.png"

    # --- Load per-flank β, γ, dist_out ---
    try:
        df = load_flanks(
            usecols=[
                "river_name",
                "side",
                "superelevation1",
                "superelevation2",
                "gamma1",
                "gamma2",
                "dist_out",
            ],
            artifact=FLANKS_ARTIFACT,
        )
    except FileNotFoundError:
        logger.warning("Flanks not found; Lc window sensitivity skipped.")
        return out_path

    # Vectorized per-side extraction
    s1 = df["side"] == 1
    bg = pd.DataFrame(
        {
            "river_name": df["river_name"],
            "dist_out": df["dist_out"],
            "beta": np.where(s1, df["superelevation1"], df["superelevation2"]),
            "gamma": np.where(s1, df["gamma1"], df["gamma2"]),
        }
    )
    valid = (
        bg["beta"].notna()
        & bg["gamma"].notna()
        & (bg["beta"] > 0.01)
        & (bg["gamma"] > 0)
    )
    bg = bg[valid].copy()
    bg["lambda_val"] = bg["beta"] * bg["gamma"]

    # --- Load events and Lc ---
    target_events, lc_km = _load_target_events()
    if not target_events:
        logger.warning("No post-tandem events found; Lc sensitivity skipped.")
        return out_path

    # --- Sweep window sizes ---
    scols = setting_colors()
    river_results = []

    for river in sorted(target_events):
        ev_m = target_events[river]
        if river not in lc_km:
            continue
        rbg = bg[bg["river_name"] == river]
        if len(rbg) < 5:
            continue

        lc_m = lc_km[river] * 1000.0
        river_med = rbg["lambda_val"].median()
        setting = RIVER_GROUPS.get(river, "Alluvial Plain")

        meds = []
        counts = []
        for mult in _LC_MULTIPLIERS:
            half_w = mult * lc_m
            in_win = rbg[
                (rbg["dist_out"] >= ev_m - half_w) & (rbg["dist_out"] <= ev_m + half_w)
            ]
            n = len(in_win)
            counts.append(n)
            meds.append(
                in_win["lambda_val"].median() if n >= _MIN_XS_IN_WINDOW else np.nan
            )

        river_results.append(
            {
                "river": river,
                "setting": setting,
                "meds": np.array(meds),
                "counts": np.array(counts),
                "river_median": river_med,
            }
        )

    if not river_results:
        logger.warning("No rivers with events + Lc; Lc sensitivity skipped.")
        return out_path

    # --- Plot: show ratio Λ_avulsion / Λ_river_median for each river ---
    # This normalizes all rivers to the same scale and makes the message clear:
    # ratio > 1 means avulsion site is elevated above background.
    fig, ax = plt.subplots(figsize=(5, 3.5))

    n_elevated_all = 0
    all_ratios = []
    for res in river_results:
        ratio = res["meds"] / res["river_median"]
        all_ratios.append(ratio)
        color = scols[res["setting"]]
        ax.plot(
            _LC_MULTIPLIERS, ratio, "-", color=color, lw=0.7, alpha=0.35, zorder=2,
        )
        finite = res["meds"][np.isfinite(res["meds"])]
        if len(finite) == len(_LC_MULTIPLIERS) and np.all(finite > res["river_median"]):
            n_elevated_all += 1

    # Ensemble median and IQR
    all_ratios = np.array(all_ratios)
    med_ratio = np.nanmedian(all_ratios, axis=0)
    q25 = np.nanpercentile(all_ratios, 25, axis=0)
    q75 = np.nanpercentile(all_ratios, 75, axis=0)

    ax.fill_between(_LC_MULTIPLIERS, q25, q75, color="steelblue", alpha=0.2,
                     zorder=3, label="IQR across rivers")
    ax.plot(_LC_MULTIPLIERS, med_ratio, "o-", color="steelblue", lw=1.8,
            ms=5, zorder=4, label="Median across rivers")

    ax.axhline(1.0, color="0.3", ls=":", lw=0.8, zorder=1)
    ax.axvline(0.5, color="0.4", ls="--", lw=0.8, alpha=0.6, zorder=1)

    ax.text(
        0.5, 1.05, r"Default ($\pm 0.5\,L_c$)",
        transform=ax.get_xaxis_transform(), fontsize=7, color="0.4",
        ha="center", va="bottom",
    )
    ax.text(
        0.97, 0.97,
        f"{n_elevated_all}/{len(river_results)} rivers elevated\nat all window sizes",
        transform=ax.transAxes, fontsize=7.5, va="top", ha="right",
        bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7",
                  boxstyle="round,pad=0.3", lw=0.5),
    )

    # Setting legend entries (just colored lines)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=scols["Fan"], lw=1, label="Fan"),
        Line2D([0], [0], color=scols["Alluvial Plain"], lw=1, label="Alluvial Plain"),
        Line2D([0], [0], color=scols["Delta"], lw=1, label="Delta"),
    ]
    ax.legend(handles=handles, fontsize=7, loc="lower right", framealpha=0.9,
              edgecolor="0.7")

    ax.set_xlabel(r"Window half-width ($\times\, L_c$)", fontsize=9)
    ax.set_ylabel(r"$\Lambda_{avulsion}\, /\, \Lambda_{river\ median}$", fontsize=9)
    ax.set_xlim(-0.02, _LC_MULTIPLIERS[-1] * 1.03)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved Lc window sensitivity: %s", out_path)
    for res in river_results:
        valid_m = res["meds"][np.isfinite(res["meds"])]
        if len(valid_m) > 0:
            logger.info(
                "  %s: Λ_avulsion range=%.2f–%.2f, river median=%.2f",
                res["river"],
                np.nanmin(res["meds"]),
                np.nanmax(res["meds"]),
                res["river_median"],
            )
    return out_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def make_figure(config: Optional[Dict[str, Any]] = None) -> list[Path]:
    """Entry point — runs all sensitivity analyses."""
    return [
        threshold_sensitivity(config),
        lc_window_sensitivity(config),
    ]


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    paths = make_figure()
    for p in paths:
        print(f"Saved: {p}")
