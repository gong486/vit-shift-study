# CIFAR-10 Shift Lab | Vision Transformers and ResNet-18

How much does a prediction depend on where an object falls relative to a patch boundary? This study shifts 10,000 CIFAR-10 images left and right by one to eight pixels and tracks individual predictions across six classifiers trained from scratch.

**A four-pixel shift changed fewer ViT/4 predictions than a two-pixel shift, yet accuracy fell.** The difference comes from which mistakes the model stopped correcting.

[Shift curves](docs/shifts.csv) · [Paired intervals](docs/paired.csv) · [Position controls](docs/position.csv) · [Reproduce the figures](#reproduce-the-figures)

![Prediction changes and accuracy by displacement, with a dip at the four-pixel patch boundary for ViT/4](docs/shifts.png)

## Why four pixels?

A standard ResNet-18 reduces a 32 × 32 image to 8 × 8 before its first residual block. Replacing the stem with a stride-one 3 × 3 convolution and removing max pooling raised recorded test accuracy from 84.33% to 92.44%. That made the first layer an interesting place to look in the transformer as well.

ViT/4 sees 64 patches per image. ViT/8 sees 16. Shifting an image by two pixels moves an edge across half a ViT/4 patch. Four pixels bring it back into alignment with the grid. Holding the weights and images fixed makes it possible to test that difference directly.

| Model | Boundary handling | Flips at 2 px | Flips at 4 px | Difference |
| --- | --- | ---: | ---: | ---: |
| ViT/4 | Reflection | 14.625% | **10.650%** | −3.975 pp |
| ViT/8 | Reflection | 16.345% | 21.995% | +5.650 pp |
| Small-image ResNet-18 | Reflection | 3.235% | 4.620% | +1.385 pp |
| ViT/4 | Circular | 15.585% | **8.305%** | −7.280 pp |

A flip is a change from the original prediction. Each distance has 20,000 predictions across both directions. Paired resampling keeps the two directions of each source image together. The dip persists when pixels wrap around the opposite edge, which preserves all image content.

## A more stable prediction can still be wrong

Breaking down ViT/4 flips under reflection padding resolves the apparent contradiction.

| Shift | Correct → wrong | Wrong → correct | Wrong → different wrong | Top-1 |
| --- | ---: | ---: | ---: | ---: |
| 2 px | 1,204 | 1,015 | 706 | 76.385% |
| 4 px | 974 | 632 | 524 | 75.620% |

At four pixels, the model lost 230 fewer correct predictions. It also corrected 383 fewer mistakes. That leaves **153 fewer correct answers** overall.

## Moving the position embeddings with the patches

A circular shift of one full patch preserves the pixels inside every patch. By default, each patch picks up the embedding of its new location. The [position control](position_control.py) carries its original embedding along instead and leaves the class token fixed.

| Base model | Shift in each direction | Fixed embeddings | Embeddings moved with patches |
| --- | ---: | ---: | ---: |
| ViT/4 | 4 px | 1,661 flips / 20,000 | **0 / 20,000** |
| ViT/8 | 8 px | 3,586 flips / 20,000 | **0 / 20,000** |

Only the order of patch tokens changes in the second condition. Queries, keys, and values move together, preserving the information aggregated by the class token. Across all four ViT configurations, the largest absolute logit difference was below 0.000006. This check requires a known, whole-patch circular shift. A partial shift changes the contents of the patches themselves.

<details>
<summary>Training configurations and checkpoint audit</summary>

The ViTs use six pre-LN blocks, three attention heads, 192-dimensional embeddings, and PyTorch multi-head attention. Both ResNets use torchvision. Validation Top-1 on a 5,000-image holdout selects each checkpoint.

| Model | Epochs | Best epoch | Logged Top-1 | Rechecked Top-1 | 1 px reflection flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 50 | 46 | 84.33% | 84.34% | 6.920% |
| Small-image ResNet-18 | 50 | 49 | 92.44% | **92.44%** | **2.655%** |
| ViT/4 | 50 | 42 | 77.33% | 77.33% | 12.000% |
| ViT/8 | 50 | 45 | 71.69% | 71.69% | 10.825% |
| ViT/4 + augmentation | 50 | 48 | 73.94% | 73.94% | 12.970% |
| ViT/4 + augmentation | 300 | 276 | 87.57% | 87.57% | 7.045% |

The standard ResNet-18 counts differ by one image. The original per-image labels were unavailable for diagnosis, so shift comparisons use rechecked predictions throughout. The augmented runs combine RandAugment, MixUp, and DropPath. The cosine schedule also changes with training length. With one seed per configuration, intervals describe test-image variation for fixed checkpoints.

</details>

## Implementation

I contributed to the original classification experiments, then unified the six configurations, separated best and resumable checkpoints, and corrected MixUp scoring to account for both labels. The shift experiments add paired image-level analysis, the position control, and an offline explorer.

| Code | Purpose |
| --- | --- |
| [ViT](src/vit.py) · [CNN](src/cnn_baseline.py) | Patch projection, position embeddings, and alternative ResNet stems. |
| [Data](src/data.py) · [Engine](src/engine.py) · [Metrics](src/utils.py) | Splits, augmentation, training, and soft-label metrics. |
| [Training](train.py) · [Models](src/models.py) | Save and restore models from checkpoint configurations. |
| [Evaluation](evaluate.py) · [Position control](position_control.py) | Export per-image predictions and measure logit differences. |
| [Analysis](analyze.py) · [Explorer](explore.py) | Rebuild tables, intervals, figures, and the interactive report. |
| [Batch evaluation](reproduce.py) · [Tests](tests/test_lab.py) | Verify shifts, position permutations, resumption, and archived results. |

## Reproduce the figures

With Python 3.10+, the bundled predictions are enough to rebuild the analysis on CPU.

```bash
python -m pip install numpy matplotlib
python analyze.py
python explore.py
```

Find the tables and figure in `docs/`. Open `outputs/explorer.html` to compare models, padding modes, and flip directions.

<details>
<summary>Train and evaluate a checkpoint</summary>

The first run downloads CIFAR-10. Omit `--epochs 1` to use the full schedule. Choose a fresh output directory for subsequent runs.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py --config results/training/vit_p4_d6_h3/config.json --epochs 1 --output-dir outputs/demo
python evaluate.py --checkpoint outputs/demo/best.pt --radius 8 --output outputs/probe/reflect
python analyze.py --root outputs/probe --out outputs/probe --tables-only
python position_control.py --checkpoint outputs/demo/best.pt
```

The [training archive](results/training) includes configurations and logs. To rerun all six checkpoints, supply the weights using the [protocol](docs/protocol.md) and run `python reproduce.py --runs outputs --data-dir data`.

</details>
