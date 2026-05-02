"""Named artifact paths for the analysis scripts.

All paths are relative to the repository root (one level above utils/).
"""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

# Primary data artifacts used by the analysis scripts
LOCAL_REGENERATED_FLANKS = (
    REPO_ROOT / "processed_data" / "all_rivers_final_flanks.csv"
)
LOCAL_REGENERATED_CLASSIFIED = (
    REPO_ROOT / "processed_data" / "all_rivers_classified_flanks.csv"
)
LOCAL_REGENERATED_FIT_RESULTS = (
    REPO_ROOT / "processed_data" / "all_rivers_final_flanks_fit_results.csv"
)

REVISED_RESULTS_DIR = REPO_ROOT / "data"


def _resolve_named_path(artifact: str, mapping: dict[str, Path], kind: str) -> Path:
    try:
        path = mapping[artifact]
    except KeyError as exc:
        valid = ", ".join(sorted(mapping))
        raise ValueError(f"Unknown {kind} artifact '{artifact}'. Expected one of: {valid}") from exc

    if not path.exists():
        raise FileNotFoundError(
            f"{kind.capitalize()} artifact '{artifact}' not found at {path}"
        )
    return path


def resolve_flanks_path(artifact: str = "local_regeneration") -> Path:
    """Return the flank-table artifact path."""
    return _resolve_named_path(
        artifact,
        {
            "local_regeneration": LOCAL_REGENERATED_FLANKS,
        },
        kind="flanks",
    )


def resolve_classified_path(artifact: str = "local_regeneration") -> Path:
    """Return the classified-flanks artifact path."""
    return _resolve_named_path(
        artifact,
        {
            "local_regeneration": LOCAL_REGENERATED_CLASSIFIED,
        },
        kind="classified",
    )


def resolve_fit_results_path(artifact: str = "local_regeneration") -> Path:
    """Return the fit-results artifact path."""
    return _resolve_named_path(
        artifact,
        {
            "local_regeneration": LOCAL_REGENERATED_FIT_RESULTS,
        },
        kind="fit-results",
    )
