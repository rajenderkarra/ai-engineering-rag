from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    entry_point = Path(__file__).resolve().parents[1] / "main.py"
    sys.path.insert(0, str(entry_point.parent))
    runpy.run_path(str(entry_point), run_name="__main__")