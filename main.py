"""
F1 RaceIQ — Pipeline Entrypoint.

Usage:
    python main.py --step all          # Run data processing + model training
    python main.py --step data         # Run data processing only
    python main.py --step train        # Run ML model training only
    streamlit run app/Home.py          # Launch interactive dashboard
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    parser = argparse.ArgumentParser(description="F1 RaceIQ pipeline runner")
    parser.add_argument("--step", choices=["all", "data", "train"], default="all")
    args = parser.parse_args()

    if args.step in ("all", "data"):
        import data_processing
        data_processing.main()

    if args.step in ("all", "train"):
        import train_models
        train_models.main()


if __name__ == "__main__":
    main()
