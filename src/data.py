"""Dataset and augmentation utilities."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


@dataclass
class LoaderBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    num_classes: int
    image_size: int


def eval_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def test_data(data_dir, download=False):
    return datasets.CIFAR10(data_dir, train=False, transform=eval_transform(), download=download)


def build_cifar10_loaders(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    val_ratio: float = 0.1,
    randaugment: bool = False,
    seed: int = 42,
    download: bool = True,
) -> LoaderBundle:
    if not 0 < int(50_000 * val_ratio) < 50_000:
        raise ValueError("Both training and validation need at least one image")

    train_transform_list = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if randaugment:
        train_transform_list.append(transforms.RandAugment(num_ops=2, magnitude=9))
    train_transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_transform = transforms.Compose(train_transform_list)
    training = datasets.CIFAR10(root=data_dir, train=True, transform=train_transform, download=download)
    # Share the images, but never apply a random training crop to validation.
    validation = copy(training)
    validation.transform = eval_transform()
    test_set = test_data(data_dir, download)

    val_size = int(len(training) * val_ratio)
    train_size = len(training) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        training, [train_size, val_size], generator=generator
    )
    val_set = Subset(validation, val_subset.indices)
    options = dict(batch_size=batch_size, num_workers=num_workers,
                   pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_subset, shuffle=True, persistent_workers=num_workers > 0, **options)
    val_loader = DataLoader(val_set, **options)
    test_loader = DataLoader(test_set, **options)
    return LoaderBundle(train_loader, val_loader, test_loader, num_classes=10, image_size=32)
