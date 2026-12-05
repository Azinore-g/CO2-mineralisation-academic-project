"""Config package."""

from .paths import (
    CMG_HOME,
    CMG_VERSION,
    CMG_GEM_EXE,
    GEM_TPL,
    GHG_TPL,
    GEO_TPL,
    OBU_TPL,
    PROJECT_ROOT,
    SRC_DIR,
    MODELS_DIR,
    RUNS_DIR,
    DATA_DIR,
    FIGS_DIR,
    ensure_dirs_exist,
)

__all__ = [
    "CMG_HOME",
    "CMG_VERSION",
    "CMG_GEM_EXE",
    "GEM_TPL",
    "GHG_TPL",
    "GEO_TPL",
    "OBU_TPL",
    "PROJECT_ROOT",
    "SRC_DIR",
    "MODELS_DIR",
    "RUNS_DIR",
    "DATA_DIR",
    "FIGS_DIR",
    "ensure_dirs_exist",
]