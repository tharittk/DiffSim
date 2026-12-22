#!/usr/bin/env python
"""
Train the conditional Flumy diffusion model on a subset of the 2D slice data
whose `isbx` value (parsed from the filename, e.g. "ng50_isbx80_seed0_...")
lies within [lower, upper] (inclusive). Both the train and the test
(validation) splits are filtered.

Everything else (model, losses, sampler, validation, checkpoints) is reused
unchanged from train_conditional_flumy.py.

Usage:
    python scripts/train_conditional_flumy_isbx.py --lower 60 --upper 100
    python scripts/train_conditional_flumy_isbx.py --lower 60 --upper 100 \
        --config configs/case1_flumy.json
"""

import argparse
import os
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_conditional_flumy as base  # noqa: E402

ISBX_PATTERN = re.compile(r"_isbx(?P<isbx>\d+)_")


def parse_isbx(path):
    m = ISBX_PATTERN.search(path.name)
    return int(m.group("isbx")) if m else None


def make_isbx_filtered_dataset(lower, upper):
    """Return a FlumyDataset subclass keeping only files with lower <= isbx <= upper."""

    class IsbxFilteredFlumyDataset(base.FlumyDataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            total = len(self.file_pairs)
            self.file_pairs = [
                (f, r)
                for f, r in self.file_pairs
                if (v := parse_isbx(f)) is not None and lower <= v <= upper
            ]
            print(
                f"[isbx filter {lower}..{upper}] {self.data_root}: "
                f"kept {len(self.file_pairs)}/{total} samples"
            )
            if not self.file_pairs:
                raise FileNotFoundError(
                    f"No samples in {self.data_root} with {lower} <= isbx <= {upper}."
                )

    return IsbxFilteredFlumyDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default="configs/case1_flumy.json")
    parser.add_argument("--lower", type=int, required=True, help="Min isbx (inclusive)")
    parser.add_argument("--upper", type=int, required=True, help="Max isbx (inclusive)")
    args = parser.parse_args()

    if args.lower > args.upper:
        parser.error(f"--lower ({args.lower}) must be <= --upper ({args.upper})")

    # main_worker builds its datasets through this module-level name.
    base.FlumyDataset = make_isbx_filtered_dataset(args.lower, args.upper)

    # Tag the run so outputs don't collide with unfiltered runs.
    timestamp = (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_isbx{args.lower}-{args.upper}"
    )

    print(f"Config: {args.config}")
    print(f"isbx range: [{args.lower}, {args.upper}]")
    base.main_worker(args.config, timestamp)


if __name__ == "__main__":
    main()
