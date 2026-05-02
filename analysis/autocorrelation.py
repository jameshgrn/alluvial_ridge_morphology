"""Autocorrelation and effective DOF analysis (Issue #10).

Two-panel diagnostic figure:
  A. Per-river raw n vs effective n (lag-1 autocorrelation correction)
  B. Per-river mixed-effects BLUPs (slope ± shrinkage) vs naive OLS slopes

Panel A uses residuals from the global raw-flank OLS H_AR~W_AR fit and
computes lag-1 effective DOF after sorting flanks within each river by
along-channel position.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from utils.io import load_flanks
from utils.rivers import RIVER_GROUPS
from utils.stats import (
    calculate_scaling_parameters,
    effective_dof,
)

logger = logging.getLogger(__name__)
FLANKS_ARTIFACT = "local_regeneration"


def make_figure(config: Optional[Dict[str, Any]] = None) -> Path:
    """Create autocorrelation / hierarchical diagnostic figure."""
    output_dir = Path(config.get("analysis", {}).get("plots_dir", "output/figures")) if config else Path("output/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "autocorrelation_effective_dof.png"

    try:
        df = load_flanks(
            usecols=["river_name", "ridge_height", "ridge_width", "side", "dist_out"],
            artifact=FLANKS_ARTIFACT,
        )
    except FileNotFoundError:
        logger.warning("Flanks not found; autocorrelation analysis skipped.")
        return out_path

    df = df[(df["ridge_height"] > 0) & (df["ridge_width"] > 0)].copy()
    df = df.sort_values(["river_name", "dist_out", "side"], ascending=[True, False, True])
    df["log_h"] = np.log10(df["ridge_height"])
    df["log_w"] = np.log10(df["ridge_width"])
    df["setting"] = df["river_name"].map(RIVER_GROUPS)

    if len(df) < 10:
        logger.warning("Insufficient data for autocorrelation analysis.")
        return out_path

    # ── Global fit for residuals (used by panel A) ────────────────────
    params = calculate_scaling_parameters(
        df["ridge_height"].values,
        df["ridge_width"].values,
        fit_type="OLS_Raw",
    )
    if params is None:
        return out_path

    slope_ols, intercept_ols = params["slope"], params["intercept"]
    df["resid"] = df["log_h"] - (intercept_ols + slope_ols * df["log_w"])

    # ── Per-river effective DOF (lag-1) ───────────────────────────────
    rivers = sorted(df["river_name"].unique())
    dof_rows = []
    for river in rivers:
        r = df[df["river_name"] == river]["resid"].to_numpy(float)
        n_raw = len(r)
        n_eff = effective_dof(r)
        dof_rows.append({
            "river": river,
            "setting": RIVER_GROUPS.get(river, "?"),
            "n_raw": n_raw,
            "n_eff": round(n_eff, 1),
            "ratio": round(n_eff / n_raw, 2) if n_raw > 0 else np.nan,
        })
    dof_df = pd.DataFrame(dof_rows)
    total_raw = dof_df["n_raw"].sum()
    total_eff = dof_df["n_eff"].sum()
    logger.info(
        "Effective DOF: total_raw=%d, total_eff=%.0f, ratio=%.2f",
        total_raw, total_eff, total_eff / total_raw,
    )
    dof_csv_path = out_path.with_suffix(".csv")
    dof_df.to_csv(dof_csv_path, index=False)
    logger.info("Saved per-river DOF table: %s", dof_csv_path)
    logger.info("Per-river DOF:\n%s", dof_df.to_string(index=False))

    # ── Mixed-effects model ───────────────────────────────────────────
    df["log_w_c"] = df["log_w"] - df["log_w"].mean()

    lme_ok = False
    blup_slopes = {}
    try:
        md = smf.mixedlm("log_h ~ log_w_c", df, groups=df["river_name"],
                         re_formula="~log_w_c")
        mdf = md.fit(reml=True, method="lbfgs", maxiter=500)
        if mdf.converged:
            lme_ok = True
            pop_slope = mdf.fe_params["log_w_c"]
            pop_ci = mdf.conf_int().loc["log_w_c"]
            slope_sd = np.sqrt(max(0, mdf.cov_re.iloc[1, 1]))
            for river, blup in mdf.random_effects.items():
                keys = list(blup.keys())
                blup_slopes[river] = pop_slope + blup.get("log_w_c", blup.get(keys[-1], 0))

            logger.info(
                "Mixed-effects: pop_slope=%.3f [%.3f, %.3f], p=%.1e, "
                "between-river SD=%.3f",
                pop_slope, pop_ci[0], pop_ci[1],
                mdf.pvalues["log_w_c"], slope_sd,
            )
    except Exception as e:
        logger.warning("Mixed-effects model failed: %s", e)

    # ── Per-river naive OLS slopes (for comparison) ───────────────────
    ols_slopes = {}
    for river in rivers:
        sub = df[df["river_name"] == river]
        if len(sub) >= 5:
            coeffs = np.polyfit(sub["log_w"].values, sub["log_h"].values, 1)
            ols_slopes[river] = coeffs[0]

    # ── Figure ────────────────────────────────────────────────────────
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 4.5))

    # Panel A: raw vs effective DOF
    x = np.arange(len(dof_df))
    bw = 0.35
    ax_a.bar(x - bw / 2, dof_df["n_raw"], bw, label="Raw $n$", color="steelblue")
    ax_a.bar(x + bw / 2, dof_df["n_eff"], bw, label="Effective $n$", color="coral")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(dof_df["river"], rotation=45, ha="right", fontsize=7)
    ax_a.set_ylabel("Degrees of freedom")
    ax_a.legend(fontsize=8)
    ax_a.set_title("A. Raw vs Effective DOF", fontsize=10)

    # Panel B: BLUP slopes vs OLS slopes
    if lme_ok and blup_slopes:
        plot_rivers = [r for r in rivers if r in blup_slopes and r in ols_slopes]
        y_pos = np.arange(len(plot_rivers))
        ols_vals = [ols_slopes[r] for r in plot_rivers]
        blup_vals = [blup_slopes[r] for r in plot_rivers]

        ax_b.scatter(ols_vals, y_pos, marker="x", color="gray", s=40, zorder=3, label="Per-river OLS")
        ax_b.scatter(blup_vals, y_pos, marker="o", color="steelblue", s=50, zorder=4, label="LME BLUP")
        ax_b.axvline(pop_slope, color="black", ls="-", lw=1.2, label=f"Population slope = {pop_slope:.2f}")
        ax_b.axvspan(pop_ci[0], pop_ci[1], color="gray", alpha=0.15, label=f"95% CI [{pop_ci[0]:.2f}, {pop_ci[1]:.2f}]")

        # Draw shrinkage arrows
        for i, r in enumerate(plot_rivers):
            ax_b.annotate("", xy=(blup_vals[i], i), xytext=(ols_vals[i], i),
                          arrowprops=dict(arrowstyle="->", color="coral", lw=0.8, alpha=0.6))

        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(plot_rivers, fontsize=7)
        ax_b.set_xlabel("H~W exponent (log-log slope)")
        ax_b.legend(fontsize=7, loc="lower right")
        ax_b.set_title("B. Hierarchical Shrinkage", fontsize=10)
    else:
        ax_b.text(0.5, 0.5, "LME did not converge", ha="center", va="center", fontsize=10)
        ax_b.set_title("B. Hierarchical Shrinkage", fontsize=10)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    fig.savefig(str(out_path.with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved autocorrelation figure: %s", out_path)
    return out_path
