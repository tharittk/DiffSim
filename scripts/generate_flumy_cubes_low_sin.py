#!/usr/bin/env python
"""
Generate 3D low-sinuosity facies cubes using Flumy.

Biases Flumy's NEXUS parameters toward straighter, less-curly channels:
    - Low sand-body extension index (isbx in 20..30, NEXUS min is 20)
    - Low net-to-gross (ng in 15..35) for faster vertical aggradation
    - Levee breaches / crevasse splays disabled (lvb=False)
    - Larger channel depth (default hmax=10.0m) for longer meander wavelengths
    - Post-launch rejection sampling by flsim.getSinuosity() <= --max_sinuosity

Usage:
    # Default sweep over ng=[15,20,25,30,35] and isbx=[20,25,30]
    python scripts/generate_flumy_cubes_low_sin.py --n_seeds 5

    # Single (ng, isbx) combo, matching generate_flumy_cubes.py workflow
    python scripts/generate_flumy_cubes_low_sin.py \
        --ng 20 --isbx 20 --n_seeds 10 --max_sinuosity 1.25 \
        --output_dir data/flumy3d/facies_low_sin

Output naming:  ng{ng}_isbx{isbx}_seed{seed}.npy
Each file is a 3D int8 array of shape (nx, ny, nz) with raw Flumy facies codes
(compatible with generate_rms_cubes.py and generate_2d_slices.py).
Simulation metrics (sinuosity, tortuosity, wavelength, cutoffs) are logged to
<output_dir>/metadata.csv.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

# Ensure project root is importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


METADATA_FIELDS = [
    "filename",
    "ng",
    "isbx",
    "seed_slot",
    "flumy_seed",
    "hmax",
    "mesh",
    "zul",
    "dz",
    "lvb",
    "sinuosity",
    "tortuosity",
    "wavelength",
    "sand_body_extension",
    "nb_cutoff",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate 3D low-sinuosity Flumy facies cubes with sinuosity filtering."
    )
    parser.add_argument("--nx", type=int, default=256, help="Grid nodes along x")
    parser.add_argument("--ny", type=int, default=256, help="Grid nodes along y")
    parser.add_argument("--mesh", type=int, default=20, help="Grid mesh size (m)")
    parser.add_argument(
        "--hmax",
        type=float,
        default=10.0,
        help="Max channel depth (m); wavelength scales linearly with hmax",
    )
    parser.add_argument(
        "--ng",
        type=int,
        nargs="+",
        default=[15, 20, 25, 30, 35],
        help="One or more net-to-gross values (0-100)",
    )
    parser.add_argument(
        "--isbx",
        type=int,
        nargs="+",
        default=[20, 25, 30],
        help="One or more sand-body extension indices (NEXUS valid range: 20-160)",
    )
    parser.add_argument("--dz", type=float, default=1.0, help="Vertical step (m)")
    parser.add_argument(
        "--zul",
        type=float,
        default=None,
        help="Reservoir height (m), default=3*hmax",
    )
    parser.add_argument(
        "--enable_lvb",
        action="store_true",
        help="Enable levee breaches / crevasse splays (default: disabled for cleaner channels)",
    )
    parser.add_argument(
        "--max_sinuosity",
        type=float,
        default=1.25,
        help="Reject realizations with sinuosity > this value (set <= 0 to disable filtering)",
    )
    parser.add_argument(
        "--max_attempts_factor",
        type=int,
        default=5,
        help="Max candidate seeds to try per accepted seed before giving up",
    )
    parser.add_argument(
        "--n_seeds",
        type=int,
        default=10,
        help="Number of accepted cubes per (ng, isbx) combination",
    )
    parser.add_argument(
        "--seed_start",
        type=int,
        default=1,
        help="Starting seed slot index (Flumy requires >= 1)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/flumy3d/facies_low_sin",
        help="Output directory for .npy files and metadata.csv",
    )
    parser.add_argument("--verbose", action="store_true", help="Flumy verbose output")
    return parser.parse_args()


def append_metadata(csv_path: Path, row: dict):
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_flumy_once(nx, ny, mesh, hmax, isbx, ng, zul, dz, lvb, flumy_seed, verbose):
    from flumy import Flumy

    nz = int(zul / dz)
    flsim = Flumy(nx, ny, mesh, verbose)
    success = flsim.launch(flumy_seed, hmax, isbx, ng, zul, -1, lvb)
    if not success:
        raise RuntimeError(f"Flumy simulation failed with seed={flumy_seed}")

    metrics = {
        "sinuosity": float(flsim.getSinuosity()),
        "tortuosity": float(flsim.getTortuosity()),
        "wavelength": float(flsim.getWavelength()),
        "sand_body_extension": float(flsim.getSandBodyExtension()),
        "nb_cutoff": int(flsim.getNbCutoff()),
    }
    facies_raw, _, _ = flsim.getBlock(dz, zb=0, nz=nz)
    return facies_raw.astype(np.int8), metrics


def main():
    args = parse_args()

    for isbx in args.isbx:
        if not (20 <= isbx <= 160):
            raise ValueError(f"Flumy NEXUS requires 20 <= isbx <= 160, got {isbx}")
    for ng in args.ng:
        if not (1 <= ng <= 99):
            raise ValueError(f"Expected 1 <= ng <= 99, got {ng}")

    zul = args.zul if args.zul is not None else 3.0 * args.hmax
    lvb = bool(args.enable_lvb)
    filter_sin = args.max_sinuosity is not None and args.max_sinuosity > 0

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_csv = output_dir / "metadata.csv"

    combos = [(ng, isbx) for ng in args.ng for isbx in args.isbx]
    print("=== Low-sinuosity Flumy 3D cube generation ===")
    print(f"Grid: {args.nx}x{args.ny}, mesh={args.mesh}m, hmax={args.hmax}m, zul={zul}m, dz={args.dz}m")
    print(f"lvb={lvb}, max_sinuosity={args.max_sinuosity if filter_sin else 'disabled'}")
    print(f"ng={args.ng}, isbx={args.isbx} ({len(combos)} combos x {args.n_seeds} seeds)")
    print(f"Output: {output_dir}\n")

    for combo_idx, (ng, isbx) in enumerate(combos, start=1):
        print(f"[{combo_idx}/{len(combos)}] ng={ng}, isbx={isbx}")
        # Track candidate offset so retries don't reuse rejected seeds
        candidate_counter = 0
        max_attempts = max(1, args.n_seeds * args.max_attempts_factor)

        for i in range(args.n_seeds):
            seed_slot = args.seed_start + i
            fname = f"ng{ng}_isbx{isbx}_seed{seed_slot}.npy"
            out_path = output_dir / fname

            if out_path.exists():
                print(f"  [skip] {out_path} already exists")
                continue

            accepted = False
            while candidate_counter < max_attempts:
                candidate_counter += 1
                flumy_seed = (seed_slot * 1000 + candidate_counter) * ng * isbx
                t0 = time.time()
                try:
                    facies_raw, metrics = run_flumy_once(
                        nx=args.nx,
                        ny=args.ny,
                        mesh=args.mesh,
                        hmax=args.hmax,
                        isbx=isbx,
                        ng=ng,
                        zul=zul,
                        dz=args.dz,
                        lvb=lvb,
                        flumy_seed=flumy_seed,
                        verbose=args.verbose,
                    )
                except RuntimeError as exc:
                    print(f"  [FAIL] slot={seed_slot} flumy_seed={flumy_seed}: {exc}", file=sys.stderr)
                    continue

                elapsed = time.time() - t0
                sinuo = metrics["sinuosity"]
                if filter_sin and sinuo > args.max_sinuosity:
                    print(
                        f"  [reject] slot={seed_slot} attempt={candidate_counter} "
                        f"sinuo={sinuo:.3f} > {args.max_sinuosity:.3f} "
                        f"(wl={metrics['wavelength']:.0f}m, cut={metrics['nb_cutoff']}, {elapsed:.1f}s)"
                    )
                    continue

                np.save(out_path, facies_raw)
                append_metadata(
                    metadata_csv,
                    {
                        "filename": fname,
                        "ng": ng,
                        "isbx": isbx,
                        "seed_slot": seed_slot,
                        "flumy_seed": flumy_seed,
                        "hmax": args.hmax,
                        "mesh": args.mesh,
                        "zul": zul,
                        "dz": args.dz,
                        "lvb": lvb,
                        **metrics,
                    },
                )
                print(
                    f"  [done] {fname} shape={facies_raw.shape} "
                    f"sinuo={sinuo:.3f} tortuo={metrics['tortuosity']:.3f} "
                    f"wl={metrics['wavelength']:.0f}m cut={metrics['nb_cutoff']} ({elapsed:.1f}s)"
                )
                accepted = True
                break

            if not accepted:
                print(
                    f"  [warn] Exhausted {max_attempts} attempts for ng={ng}, isbx={isbx} "
                    f"at slot={seed_slot}; consider raising --max_sinuosity or --max_attempts_factor.",
                    file=sys.stderr,
                )
                break


if __name__ == "__main__":
    main()
