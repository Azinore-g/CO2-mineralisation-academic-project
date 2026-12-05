"""
This module contains the paths used in the project.
When it desired to make changes to the paths of the project due to devce changes, it is recommended to make changes in this file.
Most important will be the CMG paths and other important environment variables that are used in the project."""

from __future__ import annotations
from pathlib import Path
import os

# make a function that returns a path object

def make_path_from_env_var(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))

# A variable for CMG root installation path
CMG_HOME: Path = make_path_from_env_var("CMG_HOME", r"C:\Program Files\CMG")

# Variable for CMG version
CMG_VERSION: str = os.environ.get("CMG_VERSION", "2021.10")

# Variable for CMG GEM Executable path (other paths can be added here as needed)
CMG_GEM_EXE: Path = CMG_HOME / "GEM" / CMG_VERSION / "Win_x64" / "EXE" / "gm202110.exe"

# Paths to the template decks that comes with the CMG installation
GEM_TPL: Path = CMG_HOME / "GEM" / CMG_VERSION / "TPL"
GHG_TPL: Path = GEM_TPL / "ghg"                         # CO2/CCUS templates
GEO_TPL: Path = GEM_TPL / "geo"                         # Geochemistry templates
OBU_TPL: Path = GEM_TPL / "obu"                         # outboard examples templates

# Get the project root directory (assuming this file is in the config directory)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1] 

# print(f"Project root directory: {PROJECT_ROOT}")

# Other related directories in this project
DATA_DIR: Path = PROJECT_ROOT / "data"          # Processed data in forms that can be used by the models (worldmodel for that matter)
RUNS_DIR: Path = PROJECT_ROOT / "runs"          # GEM outputs are saved in this directory
MODELS_DIR: Path = PROJECT_ROOT / "models"      # This is where the models are saved
FIGS_DIR: Path = PROJECT_ROOT / "figs"          # This is where the figures are saved
SRC_DIR: Path = PROJECT_ROOT / "src"            # this is where the source code is located

# Function to create directories if they don't exist
def ensure_dirs_exist() -> None:
    dirs = [SRC_DIR, RUNS_DIR, MODELS_DIR, DATA_DIR, FIGS_DIR]
    for dir in dirs:
        dir.mkdir(parents=True, exist_ok=True)

ensure_dirs_exist()