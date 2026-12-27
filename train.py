from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from src.data import build_cifar10_loaders
from src.engine import evaluate, train_one_epoch
from src.models import build_model
from src.utils import append_csv, count_parameters, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ViT/ResNet on CIFAR-10")

    # Data
    parser.add_argument("--config", type=Path, help="Training settings from a config.json")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./outputs/vit_cifar10")
    parser.set_defaults(dataset="cifar10", image_size=32, num_classes=10)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--no-download", action="store_true", help="Disable automatic CIFAR-10 download")
    parser.add_argument("--num-workers", type=int, default=2)

    # Model
    parser.add_argument("--model", default="vit", choices=["vit", "resnet18", "resnet18_original"])
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=3)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--attention-dropout", type=float, default=0.1)
    parser.add_argument("--stochastic-depth", type=float, default=0.0)

    # Optimization
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # Augmentation
    parser.add_argument("--randaugment", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--mixup-alpha", type=float, default=0.0)

    # Misc
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--resume", action="store_true", help="Continue from last.pt in output-dir")
    opts, _ = parser.parse_known_args()
    if opts.config:
        config = json.loads(opts.config.read_text(encoding="utf-8"))
        for key in ("config", "output_dir", "data_dir", "device", "resume", "no_download"):
            config.pop(key, None)
        if config.keys() - vars(opts).keys():
            parser.error("Unknown settings in config.json")
        parser.set_defaults(**config)
    args = parser.parse_args()
    del args.config
    if args.epochs < 1 or args.batch_size < 1 or args.dataset != "cifar10":
        parser.error("Expected CIFAR-10 and positive epochs and batch size")
    return args


def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "best.pt"
    last = output_dir / "last.pt"
    history = output_dir / "metrics.csv"
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        saved = checkpoint["args"]
        for key in ("data_dir", "output_dir", "device", "no_download", "num_workers", "log_interval"):
            saved[key] = getattr(args, key)
        args = argparse.Namespace(**saved)
        if not ckpt_path.exists() or not history.exists():
            raise ValueError("Resume requires best.pt and metrics.csv in the run directory")
        if len(history.read_text().splitlines()) != checkpoint["epoch"] + 1:
            raise ValueError("Checkpoint and CSV disagree. Check the last logged epoch.")
    elif any(path.exists() for path in (ckpt_path, last, history, output_dir / "config.json")):
        raise FileExistsError("Choose a new --output-dir or pass --resume to continue")

    set_seed(args.seed)
    loaders = build_cifar10_loaders(
        args.data_dir, args.batch_size, args.num_workers, args.val_ratio,
        args.randaugment, args.seed, download=not args.no_download,
    )
    args.num_classes = loaders.num_classes
    args.image_size = loaders.image_size

    device = torch.device(args.device)
    model = build_model(args).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 1
    best_val_top1 = -1.0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_top1 = checkpoint["best_val_top1"]
        del checkpoint

    print(f"Model: {args.model}, parameters: {count_parameters(model):,}, device: {device}")
    save_json(vars(args), output_dir / "config.json")

    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=loaders.train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            num_classes=args.num_classes,
            criterion=criterion,
            mixup_alpha=args.mixup_alpha,
            grad_clip=args.grad_clip,
            log_interval=args.log_interval,
        )
        val_metrics = evaluate(model, loaders.val_loader, device, criterion, prefix="val")

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **{k: round(v, 6) for k, v in train_metrics.items()},
            **{k: round(v, 6) for k, v in val_metrics.items()},
        }
        scheduler.step()
        append_csv(row, output_dir / "metrics.csv")
        print(row)

        if val_metrics["val_top1"] > best_val_top1:
            best_val_top1 = val_metrics["val_top1"]
            save_checkpoint({
                "epoch": epoch, "model": model.state_dict(), "args": vars(args),
                "best_val_top1": best_val_top1,
            }, ckpt_path)
        save_checkpoint({
            "epoch": epoch, "model": model.state_dict(), "args": vars(args),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "best_val_top1": best_val_top1,
        }, last)

    print("Evaluating best checkpoint on test set...")
    best = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"])
    test_metrics = evaluate(model, loaders.test_loader, device, criterion, prefix="test")
    print(json.dumps(test_metrics, indent=2))
    save_json(test_metrics, output_dir / "test_metrics.json")


if __name__ == "__main__":
    main()
