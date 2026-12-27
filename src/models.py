"""Keep the original state dict layout so older runs can be evaluated directly."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from .cnn_baseline import build_resnet18, build_resnet18_original
from .vit import build_vit_from_args


def build_model(args) -> nn.Module:
    if args.model == "vit":
        return build_vit_from_args(args)
    if args.model == "resnet18":
        return build_resnet18(num_classes=args.num_classes)
    if args.model == "resnet18_original":
        return build_resnet18_original(num_classes=args.num_classes)
    raise ValueError(f"Unknown model: {args.model}")


def load_model(path: Path, device: str):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    args = SimpleNamespace(**checkpoint["args"])
    model = build_model(args)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), args, checkpoint["epoch"]
