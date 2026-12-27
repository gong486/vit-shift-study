"""Rebuild the shift analysis from class IDs. No PyTorch or images required."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def paired_interval(delta, draws=10000, seed=42):
    """Bootstrap whole images. Each image contributes one signed difference."""
    # Only five distinct differences are possible with two directions per image.
    values, counts = np.unique(delta, return_counts=True)
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(len(delta), counts / len(delta), size=draws)
    means = (samples @ values) / len(delta)
    return np.percentile(means, [2.5, 97.5])


def summarize(labels, predictions):
    """Column order is clean, -1, +1, -2, +2, ... in pixels."""
    n = len(labels)
    if predictions.ndim != 2 or predictions.shape[0] != n or not n:
        raise ValueError("Expected one prediction row per image")
    if predictions.shape[1] % 2 == 0:
        raise ValueError("Missing one direction for a shift")
    clean = predictions[:, :1]
    pairs = predictions[:, 1:].reshape(n, -1, 2)
    changed = (pairs != clean[:, :, None]).mean(axis=2) * 100
    correct = (pairs == labels[:, None, None]).mean(axis=2) * 100
    clean_acc = 100 * (clean[:, 0] == labels).mean()
    rows = [(0, clean_acc, 0.0)]
    for d in range(changed.shape[1]):
        rows.append((d + 1, correct[:, d].mean(), changed[:, d].mean()))
    return rows, changed


def write_table(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def analyze(root, out):
    out.mkdir(exist_ok=True, parents=True)
    summary, contrasts = [], []
    labels = None
    clean = {}
    for path in sorted(root.glob("*/*/predictions.npz")):
        run = path.parent.name
        padding = path.parent.parent.name
        meta = json.loads(path.with_name("evaluation.json").read_text())
        with np.load(path, allow_pickle=False) as data:
            y, pred = data["labels"], data["predictions"]
        if labels is None:
            labels = y
        if not np.array_equal(labels, y) or pred.shape != (meta["n"], 2 * meta["radius"] + 1):
            raise ValueError(f"Unexpected labels or dimensions in {path}")
        if padding != meta["padding"] or not np.array_equal(clean.setdefault(run, pred[:, 0]), pred[:, 0]):
            raise ValueError(f"Padding or clean prediction mismatch in {path}")
        rows, changes = summarize(y, pred)
        if not np.isclose(rows[0][1], meta["test_top1"]):
            raise ValueError(f"Clean accuracy mismatch in {path}")
        for d, acc, flip in rows:
            summary.append([run, padding, d, f"{acc:.3f}", f"{flip:.3f}"])
        if changes.shape[1] >= 4:
            delta = changes[:, 3] - changes[:, 1]
            low, high = paired_interval(delta)
            contrasts.append([run, padding, f"{delta.mean():.3f}", f"{low:.3f}", f"{high:.3f}"])
    if not summary:
        raise ValueError("No predictions found. Expected <root>/<padding>/<run>/predictions.npz")
    write_table(out / "shifts.csv", ["run", "padding", "px", "top1_pct", "flip_pct"], summary)
    write_table(out / "paired.csv", ["run", "padding", "flip_4_minus_2_pp", "lo95", "hi95"], contrasts)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with (out / "shifts.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    models = [
        ("vit_p4_d6_h3", "ViT / 4", "#c24826", "o"),
        ("vit_p8_d6_h3", "ViT / 8", "#6556af", "s"),
        ("resnet18_increased", "ResNet-18 · 3×3", "#007d77", "D"),
    ]
    panels = [("reflect", "flip_pct", "A    Prediction changes"),
              ("reflect", "top1_pct", "B    Top-1 accuracy"),
              ("circular", "flip_pct", "C    Prediction changes")]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.9))
    fig.subplots_adjust(left=.055, right=.985, top=.69, bottom=.15, wspace=.25)
    fig.text(.022, .9, "Moving a 32 × 32 image", fontsize=20, weight="bold", color="#122539")
    fig.text(.023, .827, "CIFAR-10   /   10,000 test images   /   average of left and right shifts",
             color="#465971", fontsize=11)
    for ax, (mode, metric, title) in zip(axs, panels):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#122539", pad=12)
        ax.set_facecolor("#f4f7fa")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dbe3ed")
        ax.set_axisbelow(True)
        ax.set_xticks(range(9))
        ax.tick_params(length=0, colors="#465971", pad=5)
        ax.set_xlabel(f"Shift (px)   /   {mode} padding", color="#465971", labelpad=9)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_ylim((60, 96) if metric == "top1_pct" else (-1, 27))
        ax.axvspan(3.8, 4.2, color="#ffe4cb", alpha=.85)
        for key, name, color, marker in models:
            series = [r for r in rows if r["run"] == key and r["padding"] == mode]
            if len(series) != 9:
                raise ValueError("The figure needs the bundled runs for shifts 0 to 8. Use --tables-only.")
            ax.plot([int(r["px"]) for r in series], [float(r[metric]) for r in series],
                    marker=marker, ms=5, color=color, lw=2.3, label=name)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", frameon=False,
               ncol=3, fontsize=11, bbox_to_anchor=(.99, .965), columnspacing=1.4)
    fig.savefig(out / "shifts.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("docs"))
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    analyze(args.root, args.out)
    if not args.tables_only:
        plot(args.out)
