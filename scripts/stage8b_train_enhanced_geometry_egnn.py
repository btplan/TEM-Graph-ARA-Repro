from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tem_graph_ara.stage8b_enhanced_geometry_egnn import main


if __name__ == "__main__":
    raise SystemExit(main())
