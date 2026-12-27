"""Core filesystem paths for ARTIC (Assessment of Respiratory and Thermal Impact from Cold)."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
DATA_CACHE_DIR = DATA_DIR / "cache"
DATA_GEO_DIR = DATA_DIR / "geo"
