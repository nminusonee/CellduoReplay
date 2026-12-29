"""Cellduo Replay (v1.0.1): Immune-Target Co-Culture Triage CLI & Self-Contained Prior Bundles."""
from __future__ import annotations

from cellduoreplay.bundle import (
    BUNDLE_FORMAT_VERSION,
    BUNDLE_V2_FORMAT_VERSION,
    MHC_I_TARGET_GENES,
    TCR_SUBUNIT_GENES,
    build_v1_bundle,
    build_v2_bundle_from_v1,
    load_progeny_from_bundle,
    load_v1_operator,
    load_v2_operator,
)

__version__ = "1.0.1"

__all__ = [
    "__version__",
    "BUNDLE_FORMAT_VERSION",
    "BUNDLE_V2_FORMAT_VERSION",
    "MHC_I_TARGET_GENES",
    "TCR_SUBUNIT_GENES",
    "build_v1_bundle",
    "build_v2_bundle_from_v1",
    "load_progeny_from_bundle",
    "load_v1_operator",
    "load_v2_operator",
]
