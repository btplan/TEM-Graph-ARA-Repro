"""CLI wrapper for finalizing manually accepted Stage 1 image selection."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tem_graph_ara.stage1_finalize_selection import main


if __name__ == "__main__":
    raise SystemExit(main())
