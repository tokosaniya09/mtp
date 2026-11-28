"""Phase 3 sweep 1: the switch time tau_c (D54). Kept for the commands in D54/D55; the sweep itself now lives in
scripts/sweep.py (D56), which this calls with --param tau_c (old option --taus = --values).

    .\\.venv\\Scripts\\python.exe scripts\\sweep_tau_c.py --workers 7
    .\\.venv\\Scripts\\python.exe scripts\\sweep_tau_c.py --aggregate --out tau_c_all
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sweep  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = ["--values" if a == "--taus" else a for a in argv]
    if "--out" not in argv:
        argv += ["--out", "tau_c"]
    return sweep.main(["--param", "tau_c"] + argv)


if __name__ == "__main__":
    sys.exit(main())
