"""Redraw the five main figures and five Extended Data figures."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PLOTS = (
    "plot_fig01_fig02.py", "plot_fig03_ed01_ed02.py",
    "plot_fig04_fig05.py", "plot_ed03_ed04_ed05.py",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--source-data", type=Path, default=ROOT / "source_data")
    parser.add_argument("--management-data", type=Path, help="Directory containing the four management tables")
    args = parser.parse_args()
    source = args.source_data.resolve()
    management = args.management_data.resolve() if args.management_data else source / "management"
    env = dict(os.environ, MPLBACKEND="Agg", OSCAR_FOREST_SOURCE_DATA=str(source),
               OSCAR_FOREST_MANAGEMENT_DATA=str(management))
    for name in PLOTS:
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / name), "--out", str(args.out.resolve())],
                       env=env, check=True)


if __name__ == "__main__":
    main()
