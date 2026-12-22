"""Compare diffusion sand probabilities with inversion sand probabilities for every horizon in an input folder.

For each `<seq>-rms[-N]` in INPUT_DIR with a matching `<seq>-sandprob[-N]` and saved inference `.npz`, writes to OUTPUT_DIR
(<hrz> is `<seq>` or `<seq>-N`):
  eval_<hrz>_<tag>_maps.png       2x2 map panel (RMS, ours, inversion, agreement)
  eval_<hrz>_<tag>_confusion.png  confusion matrix
  eval_<hrz>_<tag>_scatter.png    ours vs inversion scatter per category
and a combined eval_metrics_<tag>.csv.

Usage: python style-matching/evals.py --ours-threshold 0.6 --inversion-threshold 0.6
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

STYLE_MATCHING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STYLE_MATCHING_DIR))

from infer import load_h05_grid, subsample_grid  # noqa: E402

RUN_TIMESTAMP = "20260818_102941"
DEFAULT_INPUT_DIR = STYLE_MATCHING_DIR / "eval-karawake"
DEFAULT_OUTPUT_DIR = Path("/mnt/sda_data/tharitt/diffsim/results") / f"eval_karawake_{RUN_TIMESTAMP}"
RESULT_TEMPLATE = "arthit_inference_{rms_name}_full_sub2_p64_s16_styleh05_sub1_samples8_steps100_eta0.npz"
# `\w*prob` also accepts misspelled inputs such as seq4-sanbprob-0
INPUT_PATTERN = re.compile(r"^(?P<seq>.+?)-(?P<kind>rms|\w*prob)(?:-(?P<idx>\d+))?$")

SAND_INDEX = 1
# category code = 2 * inversion_is_sand + ours_is_sand
CATEGORY_NAMES = ["TN", "FP", "FN", "TP"]
CATEGORY_COLORS = ["#3E3E3E", "#D95F02", "#7570B3", "#E6B422"]
category_cmap = ListedColormap(CATEGORY_COLORS)


def read_petrel_points(path):
    return np.loadtxt(path, comments="#", usecols=(0, 1, 2), dtype=np.float64)


def points_to_grid(points, georef, shape):
    """Block-average scattered (x, y, z) points onto prediction-grid cells using the georef affine."""
    x_aff, y_aff = georef["x_affine"], georef["y_affine"]
    inverse = np.linalg.inv(np.array([[x_aff[1], x_aff[2]], [y_aff[1], y_aff[2]]]))
    cols, rows = np.floor(inverse @ np.stack([points[:, 0] - x_aff[0], points[:, 1] - y_aff[0]]) + 0.5).astype(np.int64)
    rows -= int(georef["row_min"])
    cols -= int(georef["col_min"])
    inside = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1]) & np.isfinite(points[:, 2])
    flat = rows[inside] * shape[1] + cols[inside]
    size = shape[0] * shape[1]
    totals = np.bincount(flat, weights=points[inside, 2], minlength=size)
    counts = np.bincount(flat, minlength=size)
    grid = np.full(size, np.nan, dtype=np.float64)
    np.divide(totals, counts, out=grid, where=counts > 0)
    return grid.reshape(shape)


def classify(ours, inversion, valid, ours_threshold, inversion_threshold):
    valid = valid & np.isfinite(ours) & np.isfinite(inversion)
    code = 2 * (inversion > inversion_threshold).astype(np.int8) + (ours > ours_threshold).astype(np.int8)
    return np.where(valid, code, -1).astype(np.int8)


def confusion_from_category(category):
    # rows: inversion (non-sand, sand); cols: ours (non-sand, sand)
    return np.bincount(category[category >= 0], minlength=4).reshape(2, 2)


def confusion_metrics(confusion):
    tn, fp, fn, tp = (int(v) for v in confusion.ravel())
    total = tn + fp + fn + tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "n": total,
        "accuracy": (tp + tn) / max(total, 1),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }


def grid_corner_xy(georef, shape):
    # the grid is rotated, so cell corners come from the full affine rather than an imshow extent
    rows, cols = np.meshgrid(
        np.arange(shape[0] + 1) - 0.5 + georef["row_min"],
        np.arange(shape[1] + 1) - 0.5 + georef["col_min"],
        indexing="ij",
    )
    x_aff, y_aff = georef["x_affine"], georef["y_affine"]
    return x_aff[0] + x_aff[1] * cols + x_aff[2] * rows, y_aff[0] + y_aff[1] * cols + y_aff[2] * rows


def plot_sand_maps(rms, rms_label, ours, inversion, category, ours_label, inversion_label, ours_threshold, inversion_threshold, georef, rms_vmax=1000):
    x_corner, y_corner = grid_corner_xy(georef, rms.shape)
    fig, axes = plt.subplots(2, 2, figsize=(24, 20 * np.ptp(y_corner) / np.ptp(x_corner) + 3), constrained_layout=True)
    axes = axes.ravel()

    def draw(axis, grid, **kwargs):
        image = axis.pcolormesh(x_corner, y_corner, np.ma.masked_invalid(grid), shading="flat", rasterized=True, **kwargs)
        axis.set_aspect("equal")
        return image

    rms_image = draw(axes[0], rms, cmap="hsv_r", vmax=0.7*rms_vmax)
    axes[0].set_title(f"{rms_label}\nRMS amplitude", fontsize=14)
    fig.colorbar(rms_image, ax=axes[0], shrink=0.7, label="RMS amplitude")

    for axis, grid, title in [
        (axes[1], ours, f"Ours: {ours_label}"),
        (axes[2], inversion, f"Inversion: {inversion_label}"),
    ]:
        image = draw(axis, grid, cmap="cividis", vmin=0, vmax=1)
        axis.set_title(f"{title}\nsand probability", fontsize=14)
        fig.colorbar(image, ax=axis, shrink=0.7, label="P(sand)")

    draw(axes[3], np.where(category >= 0, category, np.nan), cmap=category_cmap, vmin=-0.5, vmax=3.5)
    axes[3].set_title(f"Agreement (ours > {ours_threshold}, inversion > {inversion_threshold})", fontsize=14)
    counts = np.bincount(category[category >= 0], minlength=4)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS[code], label=f"{CATEGORY_NAMES[code]} ({counts[code]:,})")
        for code in (3, 0, 1, 2)
    ]
    axes[3].legend(handles=handles, loc="upper right", fontsize=11)
    for axis in axes:
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        axis.ticklabel_format(useOffset=False, style="plain")
    return fig


def plot_confusion(confusion, ours_threshold, inversion_threshold, title_prefix=""):
    row_pct = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    fig, axis = plt.subplots(figsize=(6, 5), constrained_layout=True)
    axis.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            axis.text(
                j, i, f"{CATEGORY_NAMES[2 * i + j]}\n{confusion[i, j]:,}\n{row_pct[i, j]:.1%} of row",
                ha="center", va="center", fontsize=12, color="white" if row_pct[i, j] > 0.5 else "black",
            )
    axis.set_xticks([0, 1], [f"non-sand (≤{ours_threshold})", f"sand (>{ours_threshold})"])
    axis.set_yticks([0, 1], [f"non-sand (≤{inversion_threshold})", f"sand (>{inversion_threshold})"])
    axis.set_xlabel("Ours (inference)")
    axis.set_ylabel("Inversion")
    axis.set_title(f"{title_prefix}Sand confusion matrix (n = {confusion.sum():,})")
    return fig


def plot_probability_scatter(ours, inversion, category, ours_threshold, inversion_threshold, categories=("TP", "FN"), title_prefix=""):
    fig, axes = plt.subplots(1, len(categories), figsize=(7 * len(categories), 6.5), constrained_layout=True, squeeze=False)
    valid = category >= 0
    y_low = min(0.0, float(np.nanmin(inversion[valid])))
    y_high = max(1.0, float(np.nanmax(inversion[valid])))
    for axis, name in zip(axes[0], categories):
        code = CATEGORY_NAMES.index(name)
        selected = category == code
        x, y = ours[selected], inversion[selected]
        axis.scatter(x, y, s=2, alpha=0.25, color=CATEGORY_COLORS[code], rasterized=True)
        axis.axvline(ours_threshold, color="k", ls="--", lw=1)
        axis.axhline(inversion_threshold, color="k", ls="--", lw=1)
        axis.plot([0, 1], [0, 1], color="gray", lw=1)
        r = np.corrcoef(x, y)[0, 1] if len(x) > 1 else np.nan
        axis.set_title(f"{title_prefix}{name}: n = {len(x):,}, Pearson r = {r:.3f}")
        axis.set_xlim(0, 1)
        axis.set_ylim(y_low, y_high)
        axis.set_xlabel("Ours: sand probability (inference)")
        axis.set_ylabel("Inversion: sand probability")
        axis.grid(alpha=0.3)
    return fig


def save(fig, path, dpi):
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  saved {path}")


def discover_inputs(input_dir):
    """Pair `<seq>-rms[-N]` with `<seq>-sandprob[-N]`; returns {hrz: (rms_path, sandprob_path)}."""
    found = {}
    for path in input_dir.iterdir():
        match = INPUT_PATTERN.match(path.name) if path.is_file() else None
        if match is None:
            continue
        key = (match["seq"], match["idx"])
        kind = "rms" if match["kind"] == "rms" else "sandprob"
        found.setdefault(key, {})[kind] = path

    pairs = {}
    for (seq, idx), paths in sorted(found.items(), key=lambda item: (item[0][0], -1 if item[0][1] is None else int(item[0][1]))):
        hrz = seq if idx is None else f"{seq}-{idx}"
        if len(paths) != 2:
            print(f"[skip] {hrz}: no matching {'sandprob' if 'rms' in paths else 'rms'} for {next(iter(paths.values())).name}")
            continue
        pairs[hrz] = (paths["rms"], paths["sandprob"])
    return pairs


def evaluate_horizon(hrz, horizon_path, inversion_path, output_dir, args, tag):
    result_path = output_dir / RESULT_TEMPLATE.format(rms_name=horizon_path.name)
    missing = [p for p in (inversion_path, result_path) if not p.is_file()]
    if missing:
        print(f"[skip] {hrz}: missing {', '.join(str(p) for p in missing)}")
        return None

    print(f"[{hrz}]")
    with np.load(result_path) as saved:
        probabilities = saved["probabilities"]
        most_likely = saved["most_likely"]

    full_rms_grid, full_georef = load_h05_grid(horizon_path)
    rms_grid, georef = subsample_grid(full_rms_grid, full_georef, args.subsample)
    if rms_grid.shape != most_likely.shape:
        print(f"[skip] {hrz}: RMS shape {rms_grid.shape} != prediction shape {most_likely.shape}; check --subsample")
        return None

    ours_sand = np.where(most_likely >= 0, probabilities[SAND_INDEX], np.nan).astype(np.float64)
    inversion_sand = points_to_grid(read_petrel_points(inversion_path), georef, most_likely.shape)
    category = classify(ours_sand, inversion_sand, np.isfinite(ours_sand), args.ours_threshold, args.inversion_threshold)
    confusion = confusion_from_category(category)

    stem = output_dir / f"eval_{hrz}_{tag}"
    save(
        plot_sand_maps(
            rms_grid, f"{horizon_path.name} (subsampled x{args.subsample})",
            ours_sand, inversion_sand, category, result_path.name, inversion_path.name,
            args.ours_threshold, args.inversion_threshold, georef, rms_vmax=args.rms_vmax,
        ),
        Path(f"{stem}_maps.png"), args.dpi,
    )
    save(plot_confusion(confusion, args.ours_threshold, args.inversion_threshold, f"{hrz}: "), Path(f"{stem}_confusion.png"), args.dpi)
    save(
        plot_probability_scatter(
            ours_sand, inversion_sand, category, args.ours_threshold, args.inversion_threshold, tuple(args.scatter), f"{hrz} ",
        ),
        Path(f"{stem}_scatter.png"), args.dpi,
    )

    metrics = {"horizon": hrz, "ours_threshold": args.ours_threshold, "inversion_threshold": args.inversion_threshold}
    metrics.update(confusion_metrics(confusion))
    print(f"  accuracy={metrics['accuracy']:.3f} precision={metrics['precision']:.3f} recall={metrics['recall']:.3f} f1={metrics['f1']:.3f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="folder containing <hrz>-rms and <hrz>-sandprob")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="folder with inference .npz; outputs are written here")
    parser.add_argument("--ours-threshold", type=float, default=0.5)
    parser.add_argument("--inversion-threshold", type=float, default=0.5)
    parser.add_argument("--subsample", type=int, default=2)
    parser.add_argument("--rms-vmax", type=float, default=1000)
    parser.add_argument("--scatter", nargs="+", default=["TP", "FN"], choices=CATEGORY_NAMES)
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()

    pairs = discover_inputs(args.input_dir)
    if not pairs:
        raise FileNotFoundError(f"No matching rms/sandprob inputs found in {args.input_dir}")

    tag = f"ours{args.ours_threshold:g}_inv{args.inversion_threshold:g}"
    rows = [
        m for hrz, (rms_path, sand_path) in pairs.items()
        if (m := evaluate_horizon(hrz, rms_path, sand_path, args.output_dir, args, tag)) is not None
    ]

    if rows:
        csv_path = args.output_dir / f"eval_metrics_{tag}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Metrics written to {csv_path}")


if __name__ == "__main__":
    main()
