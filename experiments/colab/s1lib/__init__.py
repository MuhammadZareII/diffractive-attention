"""Stage -1: digital surrogate ladder for trained attention heads.

Everything here is digital. No optics, no wave simulation. The best achievable
digital fit is a mathematical upper bound on what the hardware can do, so a
failure here cannot be rescued by mask design.

The number this package exists to produce is the gap between the best quadratic
fit (S3) and the best trilinear fit (S4) to the same trained attention head.
"""

# Bumped whenever a module is ADDED, so a stale upload is detected by name
# rather than by an ImportError three cells later.
BUNDLE_VERSION = "2026-08-02.9"
REQUIRED_MODULES = (
    "config", "contract", "extract", "linalg", "metrics",
    "prereg", "progress", "runner", "students", "teachers", "backend",
)


def check_complete():
    """Raise a useful message if the installed copy is missing modules."""
    import importlib
    missing = []
    for m in REQUIRED_MODULES:
        try:
            importlib.import_module(f"{__name__}.{m}")
        except ImportError:
            missing.append(m)
    if missing:
        raise ImportError("\n".join([
            f"s1lib is incomplete -- missing {missing}.",
            f"  This copy predates bundle {BUNDLE_VERSION}.",
            "  Upload the current stage_minus1_bundle.zip and replace the",
            "  WHOLE folder. Do not merge file-by-file: a half-updated copy",
            "  is worse than an old one, because the parts disagree.",
            "  If you have more than one copy in Drive, delete the old one --",
            "  the notebook searches for run_pilot.py and may find it first.",
        ]))
    return BUNDLE_VERSION


__all__ = [
    "backend",
    "progress",
    "config",
    "contract",
    "linalg",
    "metrics",
    "students",
    "teachers",
    "extract",
]
