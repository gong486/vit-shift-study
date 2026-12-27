"""Build a self-contained HTML view of the prediction changes."""
import argparse
import json
from pathlib import Path

import numpy as np


def breakdown(y, pred):
    """Separate new mistakes, corrections, and changes between two wrong labels."""
    clean = pred[:, :1]
    right = clean == y[:, None]
    rows = []
    for d in range(1, (pred.shape[1] + 1) // 2):
        shifted = pred[:, 2*d-1:2*d+1]
        correct = shifted == y[:, None]
        lost = (right & ~correct).sum()
        fixed = (~right & correct).sum()
        other = (~right & ~correct & (shifted != clean)).sum()
        assert lost + fixed + other == (shifted != clean).sum()
        assert 2 * right.sum() - lost + fixed == correct.sum()
        rows.append([int(v) for v in (lost, fixed, other, correct.sum())])
    return rows


def build(root, output):
    data = {}
    for path in sorted(root.glob("*/*/predictions.npz")):
        with np.load(path) as archive:
            labels = archive["labels"]
            pred = archive["predictions"]
        if pred.shape != (10000, 17):
            raise ValueError("The explorer expects 10,000 test images and shifts 1 to 8")
        key = path.parent.name + "/" + path.parent.parent.name
        data[key] = breakdown(labels, pred)
    template = Path(__file__).with_name("docs") / "explorer.template.html"
    page = template.read_text(encoding="utf-8")
    if len(data) != 12 or any(key.split("/")[0] not in page for key in data):
        raise ValueError("Expected all six runs under both padding modes")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page.replace("/*DATA*/", json.dumps(data)), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("outputs/explorer.html"))
    args = parser.parse_args()
    build(args.root, args.out)
