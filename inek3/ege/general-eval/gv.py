"""Launcher: `python -I gv.py run|compare|decision|oracle|cost|power|replay ...` runs THIS folder's geneval package.

Needed because `python -I -m geneval.run` ignores the working directory and would import whatever `geneval` the venv
has installed (venv-geneval has round 1's copy installed). -I is our rule for code that reads downloaded data.
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    mod = sys.argv.pop(1)
    importlib.import_module(f"geneval.{mod}").main()
