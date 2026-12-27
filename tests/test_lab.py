import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import train
from analyze import analyze, paired_interval, summarize
from evaluate import shifted_views
from explore import breakdown
from position_control import compare
from src.data import LoaderBundle
from src.models import load_model
from src.utils import accuracy
from src.vit import ViTConfig, VisionTransformer


class ProtocolTests(unittest.TestCase):
    def test_changes_by_outcome(self):
        pred = np.array([[1, 2, 1], [0, 1, 2]])
        self.assertEqual(breakdown(np.array([1, 1]), pred), [[1, 1, 1, 2]])

    def test_direction_and_border(self):
        x = torch.arange(4).reshape(1, 1, 1, 4)
        clean, left, right = shifted_views(x, 1, "reflect")
        self.assertTrue(torch.equal(x, clean))
        self.assertEqual(left.flatten().tolist(), [1, 2, 3, 2])
        self.assertEqual(right.flatten().tolist(), [1, 0, 1, 2])
        for offset, view in zip([0, -1, 1, -2, 2], shifted_views(x, 2, "circular")):
            self.assertTrue(torch.equal(view, x.roll(offset, dims=-1)))

    def test_flip_can_fix_a_mistake(self):
        rows, _ = summarize(np.array([1, 0]), np.array([[0, 1, 1], [0, 0, 0]]))
        self.assertEqual(rows, [(0, 50, 0), (1, 100, 50)])
        with self.assertRaises(ValueError):
            summarize(np.array([1]), np.array([[1, 1]]))

    def test_paired_interval(self):
        np.testing.assert_array_equal(paired_interval(np.full(100, -50)), [-50, -50])

    def test_archived_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            analyze(Path("results"), Path(tmp))
            for table in ["shifts.csv", "paired.csv"]:
                self.assertEqual((Path(tmp) / table).read_text(), (Path("docs") / table).read_text())
        with open("docs/position.csv") as stream:
            for row in csv.DictReader(stream):
                path = Path("results/circular") / row["run"] / "predictions.npz"
                with np.load(path) as data:
                    pred = data["predictions"]
                i = 2 * int(row["px"])
                flips = (pred[:, i-1:i+1] != pred[:, :1]).sum()
                self.assertEqual(flips, int(row["fixed_flips"]))

    def test_best_epoch(self):
        for run in Path("results/training").iterdir():
            with (run / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), json.loads((run / "config.json").read_text())["epochs"])
            best = max(rows, key=lambda r: float(r["val_top1"]))
            evaluation = Path("results/reflect") / run.name / "evaluation.json"
            self.assertEqual(int(best["epoch"]), json.loads(evaluation.read_text())["epoch"])


class ModelTests(unittest.TestCase):
    def test_soft_targets(self):
        logits = torch.tensor([[4., 1., 2.]])
        soft = torch.tensor([[.75, .25, 0.]])
        top1, top5 = accuracy(logits, soft)
        self.assertEqual((top1.item(), top5.item()), (75, 100))

    def test_invalid_geometry(self):
        for cfg in [ViTConfig(patch_size=3), ViTConfig(num_heads=5), ViTConfig(stochastic_depth=1)]:
            with self.assertRaises(ValueError):
                VisionTransformer(cfg)

    def test_whole_patch_permutation(self):
        model = VisionTransformer(ViTConfig(embed_dim=24, depth=1)).eval()
        before = model.pos_embed.detach().clone()
        images = torch.randn(3, 3, 32, 32)
        _, total, _, _, error = compare(model, [(images, None)], "cpu")
        self.assertEqual(total, 6)
        self.assertLess(float(error), 1e-5)
        torch.testing.assert_close(model.pos_embed, before)

    def test_training_resume_and_reload(self):
        data = TensorDataset(torch.randn(5, 3, 32, 32), torch.arange(5))
        loader = DataLoader(data, batch_size=3)
        bundle = LoaderBundle(loader, loader, loader, 10, 32)
        with tempfile.TemporaryDirectory() as tmp, patch("train.build_cifar10_loaders", return_value=bundle):
            args = ["train.py", "--output-dir", tmp, "--epochs", "2", "--device", "cpu",
                    "--config", "results/training/vit_p4_aug_reg_50/config.json",
                    "--depth", "1", "--embed-dim", "24"]
            real_train = train.train_one_epoch

            def interrupt(**kwargs):
                if kwargs["epoch"] == 2:
                    raise InterruptedError()
                return real_train(**kwargs)

            with patch("sys.argv", args), patch("train.train_one_epoch", interrupt):
                with self.assertRaises(InterruptedError):
                    train.main()
            with patch("sys.argv", args):
                with self.assertRaises(FileExistsError):
                    train.main()
            with patch("sys.argv", ["train.py", "--resume", "--output-dir", tmp, "--device", "cpu"]):
                train.main()
            with (Path(tmp) / "metrics.csv").open() as stream:
                self.assertEqual([r["epoch"] for r in csv.DictReader(stream)], ["1", "2"])
            model, cfg, _ = load_model(Path(tmp) / "best.pt", "cpu")
            self.assertEqual(cfg.embed_dim, 24)
            self.assertEqual(model(data.tensors[0]).shape, (5, 10))
