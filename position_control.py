"""Move the learned patch positions with whole-patch circular shifts."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from analyze import write_table
from src.data import test_data
from src.models import load_model


def roll_positions(pos, grid, steps):
    """Keep CLS fixed and roll each row of the patch grid independently."""
    patches = pos[:, 1:].reshape(1, grid, grid, -1)
    moved = patches.roll(steps, dims=2).flatten(1, 2)
    return torch.cat((pos[:, :1], moved), dim=1)


@torch.inference_mode()
def compare(model, loader, device):
    patch = model.cfg.patch_size
    grid = model.cfg.image_size // patch
    positions = model.pos_embed.clone()
    total = fixed = moved = 0
    max_diff = 0.0
    try:
        for images, _ in loader:
            images = images.to(device)
            model.pos_embed.copy_(positions)
            original = model(images)
            reference = original.argmax(1)
            for sign in (-1, 1):
                rolled = images.roll(sign * patch, dims=-1)
                model.pos_embed.copy_(positions)
                fixed += (model(rolled).argmax(1) != reference).sum().item()
                model.pos_embed.copy_(roll_positions(positions, grid, sign))
                logits = model(rolled)
                moved += (logits.argmax(1) != reference).sum().item()
                max_diff = max(max_diff, (logits - original).abs().max().item())
                total += len(images)
    finally:
        model.pos_embed.copy_(positions)
    return patch, total, fixed, moved, f"{max_diff:.8g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs="+", type=Path, required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, default=Path("outputs/position.csv"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    dataset = test_data(args.data_dir)
    loader = DataLoader(dataset, batch_size=128, shuffle=False)
    rows = []
    for path in args.checkpoint:
        model, cfg, _ = load_model(path, args.device)
        if cfg.model != "vit" or cfg.dataset != "cifar10":
            parser.error("Expected a CIFAR-10 ViT checkpoint")
        rows.append([path.resolve().parent.name, *compare(model, loader, args.device)])
        print(rows[-1], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_table(args.out, ["run", "px", "views", "fixed_flips", "moved_flips", "max_logit_error"], rows)


if __name__ == "__main__":
    main()
