"""Downstream geometry and lambda dominance figure (Figure 8).

Ported from alluvial_ridges/analysis/create_publication_geometry_figure.py
and alluvial_ridges/analysis/analyze_har_sar_relationships.py.

Produces a 3-river × 3-column figure showing downstream evolution of:
  Col 1: H_AR, H_M (left axis) and S_AR, S_M (right axis)
  Col 2: β (left axis) and γ (right axis)
  Col 3: Λ = β×γ with dominance coloring
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
import matplotlib.collections
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from utils.rivers import RIVER_GROUPS, RIVER_DISPLAY_NAMES

logger = logging.getLogger(__name__)

RIVERS_TO_PLOT = ["BEMARIVO", "MANGOKY", "VENEZ_2023"]
DEFAULT_ROLLING_WINDOW = 5
RIVER_NAME_COL = "river_name"
RAW_POINT_SIZE = 3
RAW_POINT_SIZE_PANEL1 = RAW_POINT_SIZE * 0.8

DOMINANCE_COLORS = {
    "β Dominant": "blue",
    "γ Dominant": "red",
    "Both High": "purple",
    "Neither Dominant": "grey",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_geometry_data() -> Optional[pd.DataFrame]:
    """Load per-river CSVs and transform to long format (one row per flank side)."""
    csv_dir = Path("data")
    csv_files = sorted(csv_dir.glob("*_final_results.csv"))
    if not csv_files:
        logger.error("No *_final_results.csv found in %s", csv_dir)
        return None
    frames = []
    for f in csv_files:
        tmp = pd.read_csv(f)
        river = f.stem.replace("_final_results", "")
        tmp["river_name"] = river
        frames.append(tmp)
    df = pd.concat(frames, ignore_index=True)
    if "river_name" not in df.columns and "river" in df.columns:
        df.rename(columns={"river": "river_name"}, inplace=True)

    rows = []
    for _, r in df.iterrows():
        base = {
            "river_name": r["river_name"],
            "dist_out": r["dist_out"],
            "sm": r["slope"],
            "hm_local": r.get("XGB_depth", r.get("channel_depth", np.nan)),
            "width": r.get("width", np.nan),
        }
        for side in [1, 2]:
            ridge_elev = r.get(f"ridge{side}_elevation", np.nan)
            fp_elev = r.get(f"floodplain{side}_elevation", np.nan)
            ridge_slope = r.get(f"ridge{side}_slope", np.nan)
            gamma_val = r.get(f"gamma{side}", np.nan)
            beta_val = r.get(f"superelevation{side}", np.nan)
            if pd.isna(ridge_slope) or pd.isna(gamma_val):
                continue
            har = ridge_elev - fp_elev if pd.notna(ridge_elev) and pd.notna(fp_elev) else np.nan
            row = dict(base)
            row["har"] = float(har) if pd.notna(har) else np.nan
            row["gamma_val"] = float(gamma_val)
            row["beta"] = float(beta_val) if not pd.isna(beta_val) else np.nan
            row["side"] = side
            rows.append(row)

    long = pd.DataFrame(rows)
    # Compute derived
    long["sar"] = long["gamma_val"] * long["sm"]
    mask_hm = long["hm_local"] > 0
    long.loc[~mask_hm, "beta"] = np.nan
    long.loc[mask_hm & long["beta"].isna(), "beta"] = (
        long.loc[mask_hm & long["beta"].isna(), "har"]
        / long.loc[mask_hm & long["beta"].isna(), "hm_local"]
    )
    long["lambda_val"] = long["beta"] * long["gamma_val"]

    # Basic filters
    long = long[
        (long["sm"] > 0)
        & (long["hm_local"] > 0)
        & (long["har"] > 0)
        & (long["gamma_val"] >= 0)
    ].copy()
    long["setting"] = long["river_name"].map(RIVER_GROUPS).fillna("Unknown")
    return long


def _load_events() -> dict:
    path = Path("data/data_dict.json")
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _load_variogram_ranges() -> dict:
    """Return {river_name: variogram_range_km} from supplementary table."""
    path = Path("data/supplementary_table_1_R1submit.csv")
    if not path.exists():
        return {}
    st = pd.read_csv(path)
    out = {}
    if "variogram_range" in st.columns and RIVER_NAME_COL in st.columns:
        for _, r in st.iterrows():
            vr = pd.to_numeric(r["variogram_range"], errors="coerce")
            if not pd.isna(vr):
                out[r[RIVER_NAME_COL]] = float(vr)
    return out


def _load_tandem_dates() -> dict:
    path = Path("data/supplementary_table_1_R1submit.csv")
    if not path.exists():
        return {}
    st = pd.read_csv(path)
    out = {}
    if "tandem_date_start" in st.columns:
        for _, r in st.iterrows():
            ds = r.get("tandem_date_start")
            if pd.isna(ds):
                continue
            for fmt in ("%m/%d/%y", "%Y-%m-%d", "%Y-%m", "%Y"):
                try:
                    out[r[RIVER_NAME_COL]] = datetime.strptime(str(ds).strip(), fmt)
                    break
                except ValueError:
                    continue
    return out


def _parse_event_date(date_str):
    for fmt in ("%Y-%m", "%Y"):
        try:
            return datetime.strptime(str(date_str).strip(), fmt)
        except ValueError:
            continue
    return None


def _find_target_events(events_data, tandem_dates):
    """Find the closest post-tandem event for each river."""
    target = {}
    for river, start_date in tandem_dates.items():
        river_events = events_data.get(river, {})
        best = None
        for etype, elist in [
            ("avulsion", river_events.get("avulsion_lines", [])),
            ("crevasse", river_events.get("crevasse_splay_lines", [])),
        ]:
            for ev in elist:
                pos = ev.get("position")
                ds = ev.get("date")
                if pos is None or ds is None:
                    continue
                ed = _parse_event_date(ds)
                if ed is None or ed <= start_date:
                    continue
                tdiff = ed - start_date
                if best is None or tdiff < best[0]:
                    best = (tdiff, {"location_m": pos * 1000.0, "type": etype})
        if best:
            target[river] = best[1]
    return target


def _compute_window(river_data, vario_range_km):
    """Compute smoothing window in # points from variogram range."""
    if vario_range_km is None or len(river_data) < 3:
        return DEFAULT_ROLLING_WINDOW
    dists = river_data["dist_out"].sort_values().values
    spacings = np.diff(dists)
    avg_spacing = np.median(spacings[spacings > 0]) if np.any(spacings > 0) else 0
    if avg_spacing <= 0:
        return DEFAULT_ROLLING_WINDOW
    vario_range_m = vario_range_km * 1000.0
    wp = int(round(vario_range_m / avg_spacing))
    wp = max(3, min(wp, len(river_data)))
    return wp


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def make_figure(config: Optional[Dict[str, Any]] = None) -> Path:
    """Create the 3×3 downstream geometry figure."""
    output_dir = (
        Path(config.get("analysis", {}).get("plots_dir", "output/figures"))
        if config
        else Path("output/figures")
    )
    output_dir = output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "Figure8_downstream_geometry.png"

    df = _load_geometry_data()
    if df is None or df.empty:
        logger.warning("No geometry data; downstream figure skipped.")
        return out_path

    events_data = _load_events()
    vario_ranges = _load_variogram_ranges()
    tandem_dates = _load_tandem_dates()
    target_events = _find_target_events(events_data, tandem_dates)

    plt.style.use("seaborn-v0_8-paper")
    plt.rcParams.update({"font.size": 10, "figure.dpi": 300})

    n_rivers = len(RIVERS_TO_PLOT)
    fig, axes = plt.subplots(
        n_rivers, 3, figsize=(7.5 * 1.3, 8), sharex=False, sharey=False
    )
    if n_rivers == 1:
        axes = np.array([axes])

    # Collect legend handles
    legend_handles = {}

    for row_idx, river in enumerate(RIVERS_TO_PLOT):
        rd = df[df[RIVER_NAME_COL] == river].sort_values("dist_out").copy()
        display = RIVER_DISPLAY_NAMES.get(river, river)
        if rd.empty:
            for j in range(3):
                axes[row_idx, j].text(
                    0.5,
                    0.5,
                    f"No data: {display}",
                    ha="center",
                    va="center",
                    transform=axes[row_idx, j].transAxes,
                )
            continue

        window = _compute_window(rd, vario_ranges.get(river))
        safe_w = max(1, window)
        can_smooth = len(rd) >= safe_w
        dist_km = rd["dist_out"] / 1000.0

        # --- Column 0: Dimensional parameters ---
        ax_dims = axes[row_idx, 0]
        ax_slope = ax_dims.twinx()

        ax_dims.scatter(
            dist_km,
            rd["har"],
            color="green",
            alpha=0.08,
            s=RAW_POINT_SIZE_PANEL1,
            label=r"$H_{AR}$ (Raw)",
            zorder=1,
        )
        ax_dims.scatter(
            dist_km,
            rd["hm_local"],
            color="green",
            marker="+",
            alpha=0.12,
            s=RAW_POINT_SIZE_PANEL1,
            label=r"$H_M$ (Raw)",
            zorder=1,
        )
        ax_slope.scatter(
            dist_km,
            rd["sar"],
            color="purple",
            alpha=0.15,
            s=RAW_POINT_SIZE_PANEL1,
            label=r"$S_{AR}$ (Raw)",
            zorder=2,
        )
        ax_slope.scatter(
            dist_km,
            rd["sm"],
            color="purple",
            marker="x",
            alpha=0.25,
            s=RAW_POINT_SIZE_PANEL1,
            label=r"$S_M$ (Raw)",
            zorder=2,
        )

        if can_smooth:
            har_r = rd["har"].rolling(safe_w, center=True, min_periods=1).mean()
            hm_r = rd["hm_local"].rolling(safe_w, center=True, min_periods=1).mean()
            sar_r = rd["sar"].rolling(safe_w, center=True, min_periods=1).mean()
            sm_r = rd["sm"].rolling(safe_w, center=True, min_periods=1).mean()
            (h1,) = ax_dims.plot(
                dist_km,
                har_r,
                color="darkgreen",
                lw=1.7,
                label=r"$H_{AR}$ Smoothed",
                zorder=4,
            )
            (h2,) = ax_dims.plot(
                dist_km,
                hm_r,
                color="darkgreen",
                ls="--",
                lw=1.7,
                label=r"$H_M$ Smoothed",
                zorder=4,
            )
            (h3,) = ax_slope.plot(
                dist_km,
                sar_r,
                color="darkmagenta",
                lw=1.5,
                label=r"$S_{AR}$ Smoothed",
                zorder=3,
            )
            (h4,) = ax_slope.plot(
                dist_km,
                sm_r,
                color="darkmagenta",
                ls="--",
                lw=1.5,
                label=r"$S_M$ Smoothed",
                zorder=3,
            )
            for key, h in [
                ("har_sm", h1),
                ("hm_sm", h2),
                ("sar_sm", h3),
                ("sm_sm", h4),
            ]:
                legend_handles.setdefault(key, h)

        ax_dims.set_ylabel(r"Height ($H_{AR}$, $H_M$) (m)", color="darkgreen")
        ax_slope.set_ylabel(r"Slope ($S_{AR}$, $S_M$) (m/m)", color="darkmagenta")
        ax_dims.tick_params(axis="y", labelcolor="darkgreen")
        ax_slope.tick_params(axis="y", labelcolor="darkmagenta")
        # Y limits
        combined_h = pd.concat([rd["har"], rd["hm_local"]]).dropna()
        if not combined_h.empty:
            h_max = combined_h.quantile(0.99) * 1.1
            if river == "VENEZ_2023":
                h_max = 30
            ax_dims.set_ylim(0, h_max)
        combined_s = pd.concat([rd["sar"], rd["sm"]]).dropna()
        if not combined_s.empty:
            auto_max = combined_s.quantile(0.99) * 1.1
            if river == "BEMARIVO":
                auto_max = 0.015
            elif river == "VENEZ_2023":
                auto_max = 0.007
            ax_slope.set_ylim(0, auto_max)
        ax_dims.grid(True, ls=":", alpha=0.5, axis="x")

        # --- Column 1: β and γ ---
        ax_beta = axes[row_idx, 1]
        ax_gamma = ax_beta.twinx()

        ax_beta.scatter(
            dist_km,
            rd["beta"],
            color="blue",
            alpha=0.15,
            s=RAW_POINT_SIZE,
            label=r"$\beta$ (Raw)",
            zorder=2,
        )
        ax_gamma.scatter(
            dist_km,
            rd["gamma_val"],
            color="red",
            alpha=0.15,
            s=RAW_POINT_SIZE,
            label=r"$\gamma$ (Raw)",
            zorder=2,
        )

        if can_smooth:
            beta_r = rd["beta"].rolling(safe_w, center=True, min_periods=1).mean()
            gamma_r = rd["gamma_val"].rolling(safe_w, center=True, min_periods=1).mean()
            (h5,) = ax_beta.plot(
                dist_km,
                beta_r,
                color="darkblue",
                lw=1.5,
                label=r"$\beta$ Smoothed",
                zorder=3,
            )
            (h6,) = ax_gamma.plot(
                dist_km,
                gamma_r,
                color="darkred",
                lw=1.5,
                label=r"$\gamma$ Smoothed",
                zorder=3,
            )
            legend_handles.setdefault("beta_sm", h5)
            legend_handles.setdefault("gamma_sm", h6)

        ax_beta.set_ylabel(r"$\beta = H_{AR}/H_M$", color="darkblue")
        ax_gamma.set_ylabel(r"$\gamma = S_{AR}/S_M$", color="darkred")
        ax_beta.tick_params(axis="y", labelcolor="darkblue")
        ax_gamma.tick_params(axis="y", labelcolor="darkred")
        b99 = rd["beta"].quantile(0.99) if not rd["beta"].isna().all() else 1.0
        ax_beta.set_ylim(0, max(1.05, b99 * 1.1))
        g99 = (
            rd["gamma_val"].quantile(0.99) if not rd["gamma_val"].isna().all() else 1.0
        )
        ax_gamma.set_ylim(0, g99 * 1.1)
        ax_beta.grid(True, ls=":", alpha=0.5, axis="x")

        # --- Column 2: Λ with dominance coloring ---
        ax_lam = axes[row_idx, 2]

        if can_smooth:
            rd["smooth_beta"] = (
                rd["beta"].rolling(safe_w, center=True, min_periods=1).mean()
            )
            rd["smooth_gamma"] = (
                rd["gamma_val"].rolling(safe_w, center=True, min_periods=1).mean()
            )
            rd["smooth_lambda"] = rd["smooth_beta"] * rd["smooth_gamma"]

            med_b = rd["smooth_beta"].median()
            med_g = rd["smooth_gamma"].median()
            bh = rd["smooth_beta"] > med_b
            gh = rd["smooth_gamma"] > med_g
            conds = [bh & ~gh, ~bh & gh, bh & gh]
            choices = ["β Dominant", "γ Dominant", "Both High"]
            rd["dominance"] = np.select(conds, choices, default="Neither Dominant")

            for dom_label, dom_color in DOMINANCE_COLORS.items():
                sub = rd[rd["dominance"] == dom_label]
                if not sub.empty:
                    ax_lam.scatter(
                        sub["dist_out"] / 1000.0,
                        sub["smooth_lambda"],
                        s=10,
                        alpha=0.7,
                        color=dom_color,
                        zorder=2,
                        label=dom_label,
                    )

            lam99 = rd["smooth_lambda"].quantile(0.99)
            ax_lam.set_ylim(0, max(1.0, lam99 * 1.1) if not pd.isna(lam99) else 5.0)
        else:
            lam_raw = rd["beta"] * rd["gamma_val"]
            ax_lam.scatter(dist_km, lam_raw, s=5, alpha=0.4, color="grey", zorder=2)

        ax_lam.set_ylabel(r"$\Lambda = \beta \times \gamma$", color="black")
        ax_lam.grid(True, ls=":", alpha=0.5, axis="x")

        # --- Avulsion event marker on all 3 columns ---
        ev = target_events.get(river)
        if ev is not None:
            ev_km = ev["location_m"] / 1000.0
            for j in range(3):
                base_ax = axes[row_idx, j]
                lbl = "Avulsion Site" if (row_idx == 0 and j == 0) else "_nolegend_"
                base_ax.axvline(
                    ev_km,
                    color="black",
                    ls="--",
                    lw=1.5,
                    alpha=0.9,
                    label=lbl,
                    zorder=4,
                )

        # --- Panel labels and river names ---
        for j in range(3):
            ax = axes[row_idx, j]
            letter = chr(65 + row_idx * 3 + j)
            ax.text(
                0.03,
                0.97,
                f"{letter})",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontweight="bold",
                fontsize=11,
            )
            # River name above each panel
            ax.set_title(display, fontsize=10, pad=4)
            ax.invert_xaxis()
            if row_idx == n_rivers - 1:
                ax.set_xlabel("Distance from Coastal Outlet (km)")

    # --- Legend ---
    # Collect unique handles from all axes
    all_h, all_l = [], []
    for r in range(n_rivers):
        for c in range(3):
            hs, ls = axes[r, c].get_legend_handles_labels()
            for h, l in zip(hs, ls):
                if l != "_nolegend_" and l not in all_l:
                    all_h.append(h)
                    all_l.append(l)
            # Twin axes
            for child in axes[r, c].get_shared_x_axes().get_siblings(axes[r, c]):
                if child is not axes[r, c]:
                    hs2, ls2 = child.get_legend_handles_labels()
                    for h, l in zip(hs2, ls2):
                        if l != "_nolegend_" and l not in all_l:
                            all_h.append(h)
                            all_l.append(l)

    # Also add twin axes handles explicitly
    for r in range(n_rivers):
        for c in range(3):
            for ch in axes[r, c].figure.axes:
                hs, ls = ch.get_legend_handles_labels()
                for h, l in zip(hs, ls):
                    if l != "_nolegend_" and l not in all_l:
                        all_h.append(h)
                        all_l.append(l)

    # Deduplicate and order legend
    seen = {}
    for h, l in zip(all_h, all_l):
        if l not in seen:
            seen[l] = h
    # Reorder: smoothed lines first, then dominance, then event
    order_pref = [
        r"$H_{AR}$ Smoothed",
        r"$H_M$ Smoothed",
        r"$S_{AR}$ Smoothed",
        r"$S_M$ Smoothed",
        r"$\beta$ Smoothed",
        r"$\gamma$ Smoothed",
        r"$H_{AR}$ (Raw)",
        r"$H_M$ (Raw)",
        r"$S_{AR}$ (Raw)",
        r"$S_M$ (Raw)",
        r"$\beta$ (Raw)",
        r"$\gamma$ (Raw)",
        "Avulsion Site",
        "β Dominant",
        "γ Dominant",
        "Both High",
        "Neither Dominant",
    ]
    final_h, final_l = [], []
    for lbl in order_pref:
        if lbl in seen:
            final_h.append(seen.pop(lbl))
            final_l.append(lbl)
    for lbl, h in seen.items():
        final_h.append(h)
        final_l.append(lbl)

    if final_h:
        leg = fig.legend(
            final_h,
            final_l,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=6,
            fontsize=8,
        )
        # Enlarge raw marker sizes in legend
        for handle in leg.legend_handles:
            if isinstance(handle, matplotlib.collections.PathCollection):
                handle.set_sizes([64])

    fig.subplots_adjust(
        left=0.1, bottom=0.16, right=0.95, top=0.98, wspace=0.7, hspace=0.30
    )

    # Shift right column slightly left
    for i in range(n_rivers):
        pos = axes[i, 2].get_position()
        axes[i, 2].set_position([pos.x0 - 0.02, pos.y0, pos.width, pos.height])

    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved downstream geometry figure: %s", out_path)
    return out_path
