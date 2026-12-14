"""Train the CPU baseline.

Training is stage P07 of the batch pipeline. This script is kept so the
original command still works; it prepares the data if needed (P01 to P03)
and runs the training stage again.

    python ml/train.py        same as: python -m pipeline run --until P07 --force P07
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.controller import PipelineController  # noqa: E402

if __name__ == "__main__":
    result = PipelineController().run(until="P07", force=["P07"])
    sys.exit(0 if "P07" in result["executed"] else 1)
