"""Quality-control flags for cross-section pick plausibility.

Flags suspicious ridge/floodplain picks that inflate superelevation.
Each flag is per-flank (side 1 and side 2 independently).
"""

import numpy as np
import pandas as pd

MAX_FP_RIDGE_DIST = 5_000  # metres
MAX_FP_BELOW_CHANNEL = 2.0  # metres
MAX_HAR_DEPTH_RATIO = 2.0  # H_AR / XGB_depth


def add_pick_qc_flags(
    df: pd.DataFrame,
    *,
    depth_col: str = "XGB_depth",
    channel_col: str = "channel_elevation",
) -> pd.DataFrame:
    """Add per-flank QC flag columns to *df* (in-place) and a summary flag.

    New columns added:
        flag_fp_far_1 / _2      : floodplain > 5 km from ridge
        flag_fp_below_ch_1 / _2 : floodplain > 2 m below channel
        flag_har_gt_2x_depth_1 / _2 : H_AR > 2× bankfull depth
        flag_suspect_pick       : True if ANY per-flank flag is True
    """
    depth = df[depth_col]
    ch = df[channel_col]

    for side in [1, 2]:
        r_e = df.get(f"ridge{side}_elevation")
        fp_e = df.get(f"floodplain{side}_elevation")
        r_d = df.get(f"ridge{side}_dist_along")
        fp_d = df.get(f"floodplain{side}_dist_along")

        if r_e is None or fp_e is None:
            continue

        fp_ridge_dist = (r_d - fp_d).abs() if (r_d is not None and fp_d is not None) else pd.Series(np.nan, index=df.index)
        h_ar = r_e - fp_e
        fp_below_ch = ch - fp_e

        df[f"flag_fp_far_{side}"] = fp_ridge_dist > MAX_FP_RIDGE_DIST
        df[f"flag_fp_below_ch_{side}"] = fp_below_ch > MAX_FP_BELOW_CHANNEL
        df[f"flag_har_gt_2x_depth_{side}"] = h_ar > (MAX_HAR_DEPTH_RATIO * depth)

    # Summary flag: any flank has any issue
    flag_cols = [c for c in df.columns if c.startswith("flag_fp_far_") or c.startswith("flag_fp_below_ch_") or c.startswith("flag_har_gt_2x_depth_")]
    df["flag_suspect_pick"] = df[flag_cols].any(axis=1)

    n_suspect = df["flag_suspect_pick"].sum()
    if n_suspect > 0:
        print(f"[QC] {n_suspect}/{len(df)} cross-sections flagged as suspect picks")
        for c in flag_cols:
            n = df[c].sum()
            if n > 0:
                print(f"  {c}: {n}")

    return df
