"""Training utilities."""
from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def accuracy(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int, ...] = (1, 5)) -> Tuple[torch.Tensor, ...]:
    """For soft labels, credit the target probability mass in the top k."""
    pred = output.topk(min(max(topk), output.size(1)), dim=1).indices
    if target.ndim == 1:
        hits = pred.eq(target[:, None]).float()
    else:
        hits = target.gather(1, pred)
    return tuple(hits[:, :k].sum(1).mean() * 100 for k in topk)


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / self.count if self.count else 0.0


def mixup_data(x: torch.Tensor, y: torch.Tensor, num_classes: int, alpha: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply MixUp augmentation and return mixed images plus soft labels."""
    if alpha <= 0:
        return x, torch.nn.functional.one_hot(y, num_classes=num_classes).float()
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    y_onehot = torch.nn.functional.one_hot(y, num_classes=num_classes).float()
    mixed_y = lam * y_onehot + (1.0 - lam) * y_onehot[index]
    return mixed_x, mixed_y


def save_json(obj: Dict, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_csv(row: Dict, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
