"""Build most-likely facies maps from exported Petrel facies-probability files.

Usage:
  python style-matching/most_likely_from_petrel.py [--input-dir out_alter] [--output-dir out_alter]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# Same code order as infer.py: 0=shale, 1=sand, 2=silt
FACIES = ["shale", "sand", "silt"]
COLORS = ["#7f7f7f", "#f2c94c", "#8fbc8f"]


def read_petrel(path):
    header = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            header.append(line)
    data = np.loadtxt(path, comments="#")
    return header, data


def process(prefix, input_dir, output_dir):
    header, base = None, None
    probabilities = []
    for name in FACIES:
        file_header, data = read_petrel(input_dir / f"{prefix}_prob_{name}.txt")
        if base is None:
            header, base = file_header, data
        elif not np.array_equal(data[:, [3, 4]], base[:, [3, 4]]):
            raise ValueError(f"{prefix}: cell order differs between probability files")
        probabilities.append(data[:, 2])
    probabilities = np.stack(probabilities)
    codes = np.argmax(probabilities, axis=0)

    out_txt = output_dir / f"{prefix}_most_likely.txt"
    with open(out_txt, "w", encoding="utf-8") as handle:
        for line in header:
            if line.startswith("# Description:"):
                line = "# Description: Most-likely facies (0=shale, 1=sand, 2=silt)\n"
            elif line.startswith("# Field: 3"):
                line = "# Field: 3 z facies\n"
            elif line.startswith("# Z_units:"):
                line = "# Z_units: facies_code\n"
            handle.write(line)
        for (x, y, _, col, row), code in zip(base, codes):
            handle.write(f"{x:.6f} {y:.6f} {int(code)} {int(col)} {int(row)}\n")

    cols, rows = base[:, 3].astype(int), base[:, 4].astype(int)
    grid = np.full((rows.max() + 1, cols.max() + 1), np.nan)
    grid[rows, cols] = codes
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(grid, cmap=ListedColormap(COLORS), vmin=-0.5, vmax=2.5, origin="lower", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2], shrink=0.7)
    cbar.ax.set_yticklabels(FACIES)
    fractions = ", ".join(f"{n} {np.mean(codes == i):.1%}" for i, n in enumerate(FACIES))
    ax.set_title(f"{prefix.removeprefix('petrel_')}\n{fractions}", fontsize=8)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    fig.tight_layout()
    out_png = output_dir / f"{prefix}_most_likely.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"{prefix}: {fractions}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=Path("out_alter"))
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or args.input_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    prefixes = sorted({p.name.split("_prob_")[0] for p in args.input_dir.glob("*_prob_*.txt")})
    for prefix in prefixes:
        if all((args.input_dir / f"{prefix}_prob_{n}.txt").exists() for n in FACIES):
            process(prefix, args.input_dir, output_dir)
        else:
            print(f"Skipping {prefix}: missing one of {FACIES}")


if __name__ == "__main__":
    main()
