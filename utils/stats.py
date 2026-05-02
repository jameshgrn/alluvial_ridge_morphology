"""Statistical utilities: binned medians, WLS regression, effective DOF."""

import logging
from typing import Dict, Optional, Tuple, Union

import numpy as np
import statsmodels.api as sm

logger = logging.getLogger(__name__)

NBINS_DEFAULT = 15


# ---------------------------------------------------------------------------
# Binned medians
# ---------------------------------------------------------------------------

def compute_binned_medians(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    min_bin_count: int = 10,
    nbins: int = NBINS_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantile-bin *x_vals*, compute robust median of *y_vals* per bin.

    Returns (median_x, median_y, lower_se_bound, upper_se_bound, bin_counts).
    SE bounds are asymmetric, derived from NMAD in log-space.
    """
    x_vals = np.asarray(x_vals)
    y_vals = np.asarray(y_vals)
    valid = (x_vals > 0) & (y_vals > 0)
    x_vals, y_vals = x_vals[valid], y_vals[valid]

    if len(x_vals) < min_bin_count * 2:
        logger.warning("Insufficient valid points (%d) for binning.", len(x_vals))
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    bin_edges = np.unique(np.quantile(x_vals, np.linspace(0, 1, nbins + 1)))
    if len(bin_edges) < 2:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    med_x, med_y, lo, hi, cnt = [], [], [], [], []
    for i in range(len(bin_edges) - 1):
        if i < len(bin_edges) - 2:
            mask = (x_vals >= bin_edges[i]) & (x_vals < bin_edges[i + 1])
        else:
            mask = (x_vals >= bin_edges[i]) & (x_vals <= bin_edges[i + 1])
        n = mask.sum()
        if n < min_bin_count:
            continue
        xb, yb = x_vals[mask], y_vals[mask]
        mx, my = np.median(xb), np.median(yb)
        log_yb = np.log(np.maximum(yb, 1e-12))
        nmad = 1.4826 * np.median(np.abs(log_yb - np.median(log_yb)))
        se = nmad / np.sqrt(n)
        med_x.append(mx)
        med_y.append(my)
        lo.append(max(1e-3, my * np.exp(-se)))
        hi.append(my * np.exp(se))
        cnt.append(n)

    if not med_x:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
    return np.array(med_x), np.array(med_y), np.array(lo), np.array(hi), np.array(cnt)


def compute_binned_medians_with_spread(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    min_bin_count: int = 10,
    nbins: int = NBINS_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Like *compute_binned_medians* but also returns p16 and p84 spread."""
    x_vals = np.asarray(x_vals)
    y_vals = np.asarray(y_vals)
    valid = (x_vals > 0) & (y_vals > 0)
    x_vals, y_vals = x_vals[valid], y_vals[valid]

    empty7 = (np.array([]),) * 7
    if len(x_vals) < min_bin_count * 2:
        return empty7

    bin_edges = np.unique(np.quantile(x_vals, np.linspace(0, 1, nbins + 1)))
    if len(bin_edges) < 2:
        return empty7

    med_x, med_y, lo, hi, cnt, p16s, p84s = [], [], [], [], [], [], []
    for i in range(len(bin_edges) - 1):
        if i < len(bin_edges) - 2:
            mask = (x_vals >= bin_edges[i]) & (x_vals < bin_edges[i + 1])
        else:
            mask = (x_vals >= bin_edges[i]) & (x_vals <= bin_edges[i + 1])
        n = mask.sum()
        if n < min_bin_count:
            continue
        xb, yb = x_vals[mask], y_vals[mask]
        mx, my = np.median(xb), np.median(yb)
        log_yb = np.log(np.maximum(yb, 1e-12))
        nmad = 1.4826 * np.median(np.abs(log_yb - np.median(log_yb)))
        se = nmad / np.sqrt(n)
        p16_log, p84_log = np.percentile(log_yb, [16, 84])
        med_x.append(mx)
        med_y.append(my)
        lo.append(max(1e-3, my * np.exp(-se)))
        hi.append(my * np.exp(se))
        cnt.append(n)
        p16s.append(np.exp(p16_log))
        p84s.append(np.exp(p84_log))

    if not med_x:
        return empty7
    return (
        np.array(med_x), np.array(med_y), np.array(lo), np.array(hi),
        np.array(cnt), np.array(p16s), np.array(p84s),
    )


# ---------------------------------------------------------------------------
# WLS / OLS scaling regression in log10 space
# ---------------------------------------------------------------------------

def calculate_scaling_parameters(
    heights: np.ndarray,
    widths: np.ndarray,
    weights: Optional[np.ndarray] = None,
    fit_type: str = "WLS_Median",
) -> Optional[Dict[str, Union[float, object]]]:
    """Fit log10(H) = intercept + slope * log10(W).

    *fit_type* can be ``'WLS_Median'`` (requires *weights*) or ``'OLS_Raw'``.
    Returns dict with slope, intercept, r_squared, p_value, std_err, power_law
    function, fit_method, and results_obj.  Returns *None* on failure.
    """
    heights = np.asarray(heights)
    widths = np.asarray(widths)
    valid = (heights > 0) & (widths > 0) & np.isfinite(heights) & np.isfinite(widths)
    if weights is not None:
        weights = np.asarray(weights)
        valid &= (weights > 0) & np.isfinite(weights)
        weights = weights[valid]
    heights, widths = heights[valid], widths[valid]

    if len(widths) < 2:
        logger.warning("Fewer than 2 valid points for scaling regression.")
        return None

    log_w = np.log10(widths)
    log_h = np.log10(heights)
    X = sm.add_constant(log_w)

    try:
        if fit_type == "WLS_Median":
            if weights is None:
                raise ValueError("Weights required for WLS_Median.")
            model = sm.WLS(log_h, X, weights=weights.astype(float))
        elif fit_type == "OLS_Raw":
            model = sm.OLS(log_h, X)
        else:
            raise ValueError(f"Unknown fit_type: {fit_type}")

        results = model.fit()
    except Exception as exc:
        logger.warning("Scaling fit failed (%s): %s", fit_type, exc)
        return None

    intercept, slope = float(results.params[0]), float(results.params[1])
    r2 = float(results.rsquared)
    p_val = float(results.pvalues[1])
    se = float(results.bse[1])

    def power_law(x):
        xp = np.maximum(np.asarray(x, float), 1e-9)
        return 10.0 ** (intercept + slope * np.log10(xp))

    return {
        "slope": slope,
        "intercept": intercept,
        "r_squared": r2,
        "p_value": p_val,
        "std_err": se,
        "power_law": power_law,
        "fit_method": fit_type,
        "results_obj": results,
    }


# ---------------------------------------------------------------------------
# Effective degrees of freedom (for autocorrelation-aware tests)
# ---------------------------------------------------------------------------

def effective_dof(residuals: np.ndarray) -> float:
    """Estimate effective DOF accounting for autocorrelation.

    Uses the lag-1 autocorrelation correction:  n_eff = n * (1 - r1) / (1 + r1).
    """
    r = np.asarray(residuals, float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 3:
        return float(n)
    r_centered = r - r.mean()
    c0 = np.dot(r_centered, r_centered) / n
    if c0 == 0:
        return float(n)
    c1 = np.dot(r_centered[:-1], r_centered[1:]) / n
    rho1 = c1 / c0
    rho1 = np.clip(rho1, -0.99, 0.99)
    return float(n * (1 - rho1) / (1 + rho1))
