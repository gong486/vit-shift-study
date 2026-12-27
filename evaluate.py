"""Evaluate CIFAR-10 checkpoints on the same images, in the same order."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data import test_data
from src.models import load_model
from src.utils import count_parameters, save_json


def shifted_views(images, radius, padding):
    """Yield the clean view first, then left/right pairs at increasing distances."""
    yield images
    if not radius:
        return
    width = images.size(-1)
    padded = F.pad(images, (radius, radius, 0, 0), mode=padding)
    for distance in range(1, radius + 1):
        for start in (radius + distance, radius - distance):
            yield padded[..., start:start + width]


@torch.inference_mode()
def predict(model, loader, device, radius, padding):
    predictions, labels = [], []
    loss = 0.0
    top5 = 0
    for images, target in loader:
        images = images.to(device)
        labels.append(target)
        target = target.to(device)
        views = shifted_views(images, radius, padding)
        logits = model(next(views))
        loss += F.cross_entropy(logits, target, reduction="sum").item()
        top5 += (logits.topk(5).indices == target[:, None]).any(1).sum().item()
        batch = [logits.argmax(1)]
        batch.extend(model(view).argmax(1) for view in views)
        predictions.append(torch.stack(batch, dim=1).cpu())

    y = torch.cat(labels).numpy()
    pred = torch.cat(predictions).numpy()
    metrics = {
        "test_loss": loss / len(y),
        "test_top1": 100 * (pred[:, 0] == y).mean(),
        "test_top5": 100 * top5 / len(y),
        "n": len(y),
        "parameters": count_parameters(model),
    }
    return metrics, y, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--radius", type=int, default=0, help="Max horizontal shift in pixels")
    parser.add_argument("--padding", choices=["reflect", "circular"], default="reflect")
    parser.add_argument("--output", type=Path, help="Save one folder per checkpoint parent")
    args = parser.parse_args()
    if not 0 <= args.radius < 32:
        parser.error("radius must be between 0 and 31")
    if args.radius and not args.output:
        parser.error("Specify --output to save shifted predictions")
    if args.output:
        names = [p.resolve().parent.name for p in args.checkpoint]
        if len(set(names)) != len(names):
            parser.error("Each checkpoint needs a distinct parent directory")

    dataset = test_data(args.data_dir, download=not args.no_download)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    for path in args.checkpoint:
        model, cfg, epoch = load_model(path, args.device)
        if cfg.dataset != "cifar10":
            parser.error(f"{path} was trained on {cfg.dataset}, expected CIFAR-10")
        metrics, y, pred = predict(model, loader, args.device, args.radius, args.padding)
        metrics.update(epoch=epoch, radius=args.radius, padding=args.padding,
                       torch=str(torch.__version__), device=args.device)
        print(path, json.dumps(metrics), flush=True)
        if args.output:
            out = args.output / path.resolve().parent.name
            save_json(metrics, out / "evaluation.json")
            np.savez_compressed(out / "predictions.npz", labels=y.astype(np.uint8),
                                predictions=pred.astype(np.uint8))


if __name__ == "__main__":
    main()
