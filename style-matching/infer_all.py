"""Run infer.py on every `<seq>-rms[-N]` horizon in an input folder.

Settings (model, style reference, tiling, sampling, OUTPUT_DIR) come from infer.py; only the horizon changes per run.
Horizons whose final .npz already exists are skipped unless --overwrite is given.

Usage:
  python style-matching/infer_all.py                      # every *-rms[-N] in eval-karawake
  python style-matching/infer_all.py seq2-rms-0 seq3-rms  # selected horizons only
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

STYLE_MATCHING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STYLE_MATCHING_DIR))

import infer  # noqa: E402

RMS_PATTERN = re.compile(r".*")


def natural_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def set_horizon(horizon_path):
    infer.HORIZON_FILE = horizon_path.name
    infer.HORIZON_PATH = horizon_path
    infer.HORIZON_TAG = horizon_path.name
    infer.RESULT_TAG = f"{infer.HORIZON_TAG}_{infer.RUN_TAG}"


def result_path(horizon_path):
    mode_label = "full" if infer.RUN_FULL_MAP else "smoke"
    return infer.OUTPUT_DIR / f"arthit_inference_{horizon_path.name}_{mode_label}_{infer.RUN_TAG}.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("horizons", nargs="*", help="horizon file names to run (default: all *-rms[-N] in --input-dir)")
    parser.add_argument("--input-dir", type=Path, default=STYLE_MATCHING_DIR /
            "alternative_sites2")
    parser.add_argument("--overwrite", action="store_true", help="re-run horizons whose output .npz already exists")
    args = parser.parse_args()

    if args.horizons:
        horizon_paths = [args.input_dir / name for name in args.horizons]
        missing = [str(path) for path in horizon_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Horizon files not found: {', '.join(missing)}")
    else:
        horizon_paths = sorted(
            (path for path in args.input_dir.iterdir() if path.is_file() and RMS_PATTERN.match(path.name)),
            key=lambda path: natural_key(path.name),
        )
    if not horizon_paths:
        raise FileNotFoundError(f"No *-rms[-N] files found in {args.input_dir}")

    print(f"Horizons ({len(horizon_paths)}): {', '.join(path.name for path in horizon_paths)}")
    completed, skipped, failed = [], [], []
    for horizon_path in horizon_paths:
        output_path = result_path(horizon_path)
        if output_path.exists() and not args.overwrite:
            print(f"\n[skip] {horizon_path.name}: {output_path.name} already exists")
            skipped.append(horizon_path.name)
            continue

        print(f"\n===== {horizon_path.name} =====")
        set_horizon(horizon_path)
        # reseed so each horizon matches a standalone infer.py run
        np.random.seed(infer.SEED)
        torch.manual_seed(infer.SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(infer.SEED)
        try:
            infer.main()
            completed.append(horizon_path.name)
        except Exception as error:  # keep going so one bad horizon does not stop the batch
            print(f"[fail] {horizon_path.name}: {type(error).__name__}: {error}")
            failed.append(horizon_path.name)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n===== Summary =====")
    print(f"Completed: {completed or '-'}")
    print(f"Skipped  : {skipped or '-'}")
    print(f"Failed   : {failed or '-'}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
