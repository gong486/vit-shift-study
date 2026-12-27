"""Training and evaluation loops."""
from __future__ import annotations

import time
from typing import Dict, Optional

import torch
from torch import nn

from .utils import AverageMeter, accuracy, mixup_data


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    num_classes: int,
    criterion: nn.Module,
    mixup_alpha: float = 0.0,
    grad_clip: float = 0.0,
    log_interval: int = 100,
) -> Dict[str, float]:
    model.train()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()
    start = time.time()

    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_alpha > 0:
            images, targets = mixup_data(images, targets, num_classes, mixup_alpha)
        outputs = model(images)
        loss = criterion(outputs, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        acc1, acc5 = accuracy(outputs.detach(), targets, topk=(1, 5))
        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(acc1.item(), batch_size)
        top5_meter.update(acc5.item(), batch_size)

        if log_interval > 0 and step % log_interval == 0:
            print(
                f"Epoch {epoch:03d} Step {step:04d}/{len(loader)} | "
                f"loss {loss_meter.avg:.4f} | top1 {top1_meter.avg:.2f} | top5 {top5_meter.avg:.2f}"
            )

    return {
        "train_loss": loss_meter.avg,
        "train_top1": top1_meter.avg,
        "train_top5": top5_meter.avg,
        "time_sec": time.time() - start,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
    prefix: str = "val",
) -> Dict[str, float]:
    model.eval()
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, targets)
        acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(acc1.item(), batch_size)
        top5_meter.update(acc5.item(), batch_size)

    return {
        f"{prefix}_loss": loss_meter.avg,
        f"{prefix}_top1": top1_meter.avg,
        f"{prefix}_top5": top5_meter.avg,
    }
