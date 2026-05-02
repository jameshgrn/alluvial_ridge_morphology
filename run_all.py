"""Run all analysis scripts and generate manuscript figures.

Usage:
    python run_all.py

Outputs are saved to output/figures/.
"""

import importlib
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# Ensure repo root is on sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Scripts to run in order, with their figure descriptions
SCRIPTS = [
    ("analysis.slope_wse_supplement", "Figure S1 — SWOT processing quality"),
    ("analysis.shape_analysis", "Figure 8 — Curvature classification"),
    ("analysis.geometric_histograms", "Figure 9 — Parameter distributions"),
    ("analysis.ridge_scaling", "Figure 10 — Ridge H_AR vs W_AR scaling"),
    ("analysis.channel_ridge", "Figure 11 — Channel-ridge scaling (6 panels)"),
    ("analysis.downstream", "Figure 12 — Downstream geometry evolution"),
    ("analysis.beta_gamma_phase", "Figure 13 — Beta-gamma phase space"),
    ("analysis.sensitivity", "Figure S2 — Threshold sensitivity"),
    ("analysis.autocorrelation", "Figure S3 — Autocorrelation / effective DOF"),
]


def main():
    output_dir = ROOT / "output" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    successes = 0
    failures = []

    for module_name, description in SCRIPTS:
        logger.info("=" * 60)
        logger.info("Running: %s", description)
        logger.info("Module: %s", module_name)
        t0 = time.time()
        try:
            mod = importlib.import_module(module_name)
            result = mod.make_figure()
            dt = time.time() - t0
            logger.info("  Done in %.1fs -> %s", dt, result)
            successes += 1
        except Exception as e:
            dt = time.time() - t0
            logger.error("  FAILED after %.1fs: %s", dt, e)
            failures.append((module_name, str(e)))

    logger.info("=" * 60)
    logger.info("Finished: %d/%d succeeded", successes, len(SCRIPTS))
    if failures:
        logger.warning("Failures:")
        for mod, err in failures:
            logger.warning("  %s: %s", mod, err)
        sys.exit(1)


if __name__ == "__main__":
    main()
