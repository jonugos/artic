"""Step 1: Verify or regenerate national TopoJSON geometries (41 ULS, 20 Districts, 308 Municipalities)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.geo.builder import build_national_geometries


def main() -> None:
    print("ARTIC PT - NATIONAL GEOMETRY BUILD (41 ULS, 20 DISTRICTS, 308 MUN)")
    out = build_national_geometries()
    for k, p in out.items():
        print(f"  [OK] {k:20s} -> {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
