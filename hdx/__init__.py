"""hdx: core simulation, plasticity gating, and statistical analysis package."""
import os
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parent
DATA_DIR = Path(os.environ.get("HDX_DATA_DIR", ROOT / "data"))
TRAJ_DIR = Path(os.environ.get("HDX_TRAJ_DIR", DATA_DIR / "trajectories"))
WEIGHTS_DIR = Path(os.environ.get("HDX_WEIGHTS_DIR", DATA_DIR / "weights"))
