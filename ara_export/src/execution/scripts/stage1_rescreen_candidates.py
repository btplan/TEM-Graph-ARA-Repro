"""CLI wrapper for Stage 1 v2 clear atom candidate re-screening."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tem_graph_ara.stage1_rescreen_candidates import main


if __name__ == "__main__":
    raise SystemExit(main())
