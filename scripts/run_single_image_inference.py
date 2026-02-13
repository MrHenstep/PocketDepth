from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.single_image_inference import run_single_image_inference


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a depth model on one test image.")
    parser.add_argument("--config", required=True, help="Path to inference YAML config")
    args = parser.parse_args()
    run_single_image_inference(args.config)


if __name__ == "__main__":
    main()
