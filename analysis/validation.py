#!/usr/bin/env python3
"""
Enhanced FABDEM vs ICESat-2 validation figure.

Improved 4-panel supplementary figure with:
  - Color-coding by geomorphic setting (Fan/Alluvial Plain/Delta)
  - Inset showing binned median error reduction
  - Marginal distributions on scatter plots
  - Enhanced annotations emphasizing key statistics
  - Publication-quality typography with LaTeX-style notation

Produces: data/validation/clean/validation_summary_enhanced.png
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats

warnings.filterwarnings("ignore", category=FutureWarning)

# Configure matplotlib for journal - no bold
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica', 'Arial', 'DejaVu Sans']
plt.rcParams['font.weight'] = 'normal'
plt.rcParams['axes.labelweight'] = 'normal'
plt.rcParams['axes.titleweight'] = 'normal'
plt.rcParams['figure.labelweight'] = 'normal'
plt.rcParams['font.size'] = 8
plt.rcParams['axes.labelsize'] = 9
plt.rcParams['axes.titlesize'] = 9
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['savefig.pad_inches'] = 0.02
plt.rcParams['axes.linewidth'] = 0.6
plt.rcParams['xtick.major.width'] = 0.6
plt.rcParams['ytick.major.width'] = 0.6

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = ROOT / "data" / "validation"
OUTPUT_DIR = ROOT / "output" / "figures"

# Geomorphic settings for color coding
GEOMORPHIC_SETTINGS = {
    "ANJOBONY": "Fan",
    "BEMARIVO": "Fan",
    "CAUCA": "Alluvial Plain",
    "CHAMA": "Alluvial Plain",
    "ELE": "Alluvial Plain",
    "LILONGWE": "Delta",
    "MANGOKY": "Delta",
    "MANIQUI": "Alluvial Plain",
    "MUSA": "Fan",
    "SARARE": "Alluvial Plain",
    "TURKWEL": "Delta",
    "UTIS": "Alluvial Plain",
    "V11_2": "Alluvial Plain",  # Zulia duplicate
    "ZULIA": "Alluvial Plain",
}

# Color scheme matching main paper
SETTING_COLORS = {
    "Fan": "#E69F00",           # Orange
    "Alluvial Plain": "#56B4E9", # Sky blue
    "Delta": "#009E73",          # Green
}

# Coded name -> display name
DISPLAY_NAMES = {
    "ANJOBONY": "Anjobony",
    "BEMARIVO": "Bemarivo",
    "CAUCA": "Rio Cauca",
    "CHAMA": "Rio Chama",
    "ELE": "Ele",
    "LILONGWE": "Linthipe",
    "MANGOKY": "Mangoky",
    "MANIQUI": "Maniqui",
    "MUSA": "Musa",
    "SARARE": "Rio Sarare",
    "TURKWEL": "Turkwel",
    "UTIS": "Rio Utis",
    "V11_2": "Rio Sarare",
    "ZULIA": "Rio Zulia",
}

# ---------------------------------------------------------------------------
# Data loading functions
# ---------------------------------------------------------------------------

def load_river_validation_csv() -> pd.DataFrame:
    """Load per-river validation statistics from clean output."""
    csv_path = VAL_DIR / "clean" / "point_level_stats.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Validation CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    # Add geomorphic setting
    df["setting"] = df["river"].map(GEOMORPHIC_SETTINGS)
    # Map coded names to display names
    df["river"] = df["river"].map(DISPLAY_NAMES).fillna(df["river"])
    return df


def load_har_comparison_csv() -> pd.DataFrame:
    """Load HAR comparison data from clean output."""
    csv_path = VAL_DIR / "clean" / "har_error.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"HAR comparison CSV not found: {csv_path}")
    return pd.read_csv(csv_path)


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------

def plot_enhanced_summary(
    point_df: pd.DataFrame,
    har_df: pd.DataFrame,
    output_path: Path,
):
    """Create enhanced 4-panel validation figure."""
    
    # Journal page width: 17 cm (6.7 inches) for double column
    fig = plt.figure(figsize=(6.7, 6))
    gs = fig.add_gridspec(2, 2, hspace=0.2, wspace=0.25, left=0.08, right=0.99, top=0.96, bottom=0.06)
    
    # Create subplots with tight layout
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    
    # Calculate key statistics
    n_rivers = len(point_df)
    median_nmad = point_df["nmad_m"].median()
    mean_bias = point_df["bias_m"].mean()
    max_bias = point_df["bias_m"].abs().max()
    
    # Total points
    total_points = point_df["n_floodplain"].sum()
    
    # Calculate bias/NMAD ratio (emphasizing small bias)
    point_df["bias_nmad_ratio"] = point_df["bias_m"].abs() / point_df["nmad_m"]
    median_bias_ratio = point_df["bias_nmad_ratio"].median()
    
    # Panel A: Per-river NMAD only
    df_sorted = point_df.sort_values("nmad_m", ascending=True)
    
    y_pos = np.arange(len(df_sorted))
    colors = [SETTING_COLORS[s] for s in df_sorted["setting"]]
    
    ax_a.barh(y_pos, df_sorted["nmad_m"], color=colors, alpha=0.85, 
             edgecolor='black', linewidth=0.5, height=0.7)
    
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(df_sorted["river"], fontsize=8)
    ax_a.set_xlabel("NMAD (m)", fontsize=9)
    ax_a.set_xlim(0, df_sorted["nmad_m"].max() * 1.15)
    ax_a.grid(axis='x', alpha=0.3, linestyle='-', linewidth=0.5)
    ax_a.set_axisbelow(True)
    
    # Panel B: Bias vs NMAD with emphasis on small bias
    for setting in SETTING_COLORS:
        mask = point_df["setting"] == setting
        if mask.any():
            ax_b.scatter(point_df.loc[mask, "bias_m"], 
                        point_df.loc[mask, "nmad_m"],
                        c=SETTING_COLORS[setting], s=80, alpha=0.8,
                        edgecolors='black', linewidths=0.5, label=setting, zorder=3)
    
    # Reference lines only - no labels
    ax_b.axhline(median_nmad, color='red', linestyle='--', alpha=0.5, linewidth=1)
    ax_b.axvline(0, color='black', linestyle='-', alpha=0.3, linewidth=1)
    
    ax_b.set_xlabel("Bias (m)", fontsize=9)
    ax_b.set_ylabel("NMAD (m)", fontsize=9)
    ax_b.set_ylim(0, point_df["nmad_m"].max() * 1.1)
    ax_b.legend(loc='lower right', fontsize=7, framealpha=0.9, title='Setting', title_fontsize=7)
    ax_b.grid(alpha=0.3, linestyle='-', linewidth=0.5)
    ax_b.set_axisbelow(True)
    
    # Panel C: HAR error distribution
    if len(har_df) > 0:
        har_err = har_df["har_error"]
        har_nmad = har_err.abs().median() * 1.4826
        
        n_bins = 50
        ax_c.hist(har_err, bins=n_bins, color="#4CAF50", 
                 alpha=0.6, edgecolor="black", linewidth=0.5)
        
        # Clean reference lines only
        ax_c.axvline(0, color='black', linewidth=1.5, linestyle='-')
        ax_c.axvline(har_nmad, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
        ax_c.axvline(-har_nmad, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
        
        ax_c.set_xlabel("$H_{AR}$ error (m)", fontsize=9)
        ax_c.set_ylabel("Count", fontsize=9)
        ax_c.grid(alpha=0.3, linestyle='-', linewidth=0.5)
        ax_c.set_axisbelow(True)
    
    # Panel D: Ridge height comparison - no marginals
    if len(har_df) > 0:
        x_data = har_df["har_is2"]
        y_data = har_df["har_fabdem_coloc"]
        
        ax_d.scatter(x_data, y_data, c="#2171b5", s=10, alpha=0.25, 
                    edgecolors="none")
        
        # Increase margin to avoid cutting off data points
        lo = min(x_data.min(), y_data.min()) - 3.0
        hi = max(x_data.max(), y_data.max()) + 3.0
        ax_d.plot([lo, hi], [lo, hi], "k--", lw=1)
        
        ax_d.set_xlabel("$H_{AR}$ ICESat-2 (m)", fontsize=9)
        ax_d.set_ylabel("$H_{AR}$ FABDEM (m)", fontsize=9)
        ax_d.set_xlim(lo, hi)
        ax_d.set_ylim(lo, hi)
        ax_d.set_aspect('equal')
        ax_d.grid(alpha=0.3, linestyle='-', linewidth=0.5)
        ax_d.set_axisbelow(True)
        ax_d.locator_params(axis='x', nbins=5)
        ax_d.locator_params(axis='y', nbins=5)
        
        # Compute metrics
        har_err = y_data.values - x_data.values
        rmse = np.sqrt(np.mean(har_err**2))
        mae = np.mean(np.abs(har_err))
        bias = np.median(har_err)
        nmad = 1.4826 * np.median(np.abs(har_err - np.median(har_err)))
        _, _, r_val, _, _ = sp_stats.linregress(x_data, y_data)
        stats_text = (
            f"n = {len(har_df)}\n"
            f"r\u00b2 = {r_val**2:.2f}\n"
            f"RMSE = {rmse:.2f} m\n"
            f"MAE = {mae:.2f} m\n"
            f"Bias = {bias:+.2f} m\n"
            f"NMAD = {nmad:.2f} m"
        )

        ax_d.text(0.97, 0.03, stats_text, transform=ax_d.transAxes,
                 fontsize=7, ha='right', va='bottom', family='monospace',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                          edgecolor='0.7', linewidth=0.5, alpha=0.9))
    
    # Panel labels - adjusted for tighter layout
    fig.text(0.02, 0.97, "(a)", fontsize=10, ha='left', va='top')
    fig.text(0.52, 0.97, "(b)", fontsize=10, ha='left', va='top')
    fig.text(0.02, 0.48, "(c)", fontsize=10, ha='left', va='top')
    fig.text(0.52, 0.48, "(d)", fontsize=10, ha='left', va='top')
    
    # No suptitle, no summary text box, no legend - clean figure
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def make_figure():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    point_df = load_river_validation_csv()
    har_df = load_har_comparison_csv()

    output_path = OUTPUT_DIR / "Figure4.png"
    plot_enhanced_summary(point_df, har_df, output_path)
    return str(output_path)


def main():
    make_figure()


if __name__ == "__main__":
    main()
