# 实验记录

## 数据和模型选择

用 `torch.Generator` 固定种子 42，从 CIFAR-10 官方训练集随机划出 45,000 张训练、5,000 张验证。按验证 Top-1 选轮次，同分保留较早的权重。以下平移分析都在完整的 10,000 张官方测试图上完成，没有根据平移结果重新选权重。

- 训练时先做带 4 像素填充的随机裁剪和水平翻转。增强组额外用 RandAugment（2 次操作，幅度 9）、MixUp（α = 0.2）和最大概率 0.1 的 DropPath。
- 全部模型用 AdamW、batch size 128、余弦退火、梯度裁剪 1.0。ViT 初始学习率 0.0003、权重衰减 0.05。ResNet 对应为 0.001 和 0.0005。架构之间没有匹配参数量、训练时间或学习率。
- `results/training/<run>/` 里是去掉机器路径的配置、历史逐轮日志和当时保存的测试指标。`resnet18_increased` 指适配 CIFAR-10 的版本，`resnet18_original` 指保留 7×7 首层和最大池化的版本。
- 老日志的 `lr` 记录调度器更新后的下一轮学习率。老版 MixUp 训练准确率只对照混合前第一张图的标签。新版记录本轮实际学习率，按混合标签在 top-k 中的概率质量计分。验证和测试一直使用真实标签。

## 改判率和配对差值

对标准化后的图像做 1 到 8 像素的整数水平平移，不做插值。镜像填充不重复最边缘的一列。循环填充把另一侧的像素接回来。两种操作都可能改变图片的自然程度，尤其是大位移。

令每张图向左和向右各移动 d 像素。两次预测分别跟原预测比较，取不同的次数除以 2，得到每张图的改判比例。再对所有图取平均。Top-1 则跟原图的真实标签比较。

以基础 ViT/4 为例，镜像补边时有 2,925 / 20,000 个 2 px 预测和 2,130 / 20,000 个 4 px 预测发生变化。4 px 减去 2 px 为 **−3.975 个百分点**，按原图配对 bootstrap 的 95% 区间为 **[−4.570, −3.380]**。循环填充时差值为 −7.280 个百分点。

[analyze.py](../analyze.py) 先在同一张图上计算两个位移的差，再以图片为单位有放回抽样 10,000 次，取 2.5% 和 97.5% 分位数。差值只有五种取值，直接按频数做多项分布抽样就能保留配对关系。这里的区间只反映固定模型下测试图片的抽样变化。2 px 和 4 px 是看过曲线后选的探索性对比，每个设置也都只有一个训练种子。

## 位置编码对照的边界

非重叠 patch 的投影卷积步幅等于卷积核宽度。循环移动一整块后，每行 token 相应地循环重排。同步重排可学习的绝对位置编码，保留 CLS，这样送入编码器的序列只变了顺序。推理模式下，各层的归一化和 MLP 对每个 token 使用同一组参数，自注意力的查询、键和值也一起重排。CLS 在原位置，因此输出应保持一致，浮点误差除外。

这个对照可以检查实现和整块位移时位置编码的影响。它没有解释半块平移造成的所有变化，也没有让模型在未知位移下自动校正。镜像边缘会引入新的 patch，不能套用这套推导。

## 从日志复核到重新训练

推荐在项目根目录运行。训练需要与本机适配的 PyTorch 和 torchvision。此次 GPU 评估用 PyTorch 2.10.0.dev20251103+cu128、torchvision 0.25.0.dev20251104+cu128。CPU 校验用 PyTorch 2.11.0 和 torchvision 0.26.0。表格和图片用 NumPy 2.2.6、Matplotlib 3.10.6 生成。

1. **复算平移曲线**。`python analyze.py` 读取 `results/{reflect,circular}/<run>/predictions.npz`。其中 `labels` 为真实类别，`predictions` 的列顺序为原图、左 1、右 1、…、左 8、右 8。只保存类别编号，无法由此重算损失、Top-5 或同步移动位置编码后的 logits。
2. **训练单个模型**。以下示例使用 4×4 patch，按配置训练 50 轮。默认数据目录是 `data`。已有数据可以加 `--no-download`。Windows 上遇到多进程问题可用 `--num-workers 0`。

```bash
python train.py --config results/training/vit_p4_d6_h3/config.json --output-dir outputs/vit_p4_d6_h3
python evaluate.py --checkpoint outputs/vit_p4_d6_h3/best.pt
python position_control.py --checkpoint outputs/vit_p4_d6_h3/best.pt
```

3. **中断后继续**。`python train.py --resume --output-dir outputs/vit_p4_d6_h3` 读取 `last.pt` 的模型、优化器、调度器和原训练配置。`best.pt` 单独保留。恢复从上一个完整轮次继续，随机增强与数据打乱顺序不保证逐位一致。请只加载可信来源的权重。
4. **完整重跑**。仓库不包含原始图像或权重。没有现成权重时，可在新的输出目录下运行下面这段 Python。六组加起来有 550 轮，建议先试单组。

```python
from pathlib import Path
import subprocess
import sys

for config in sorted(Path("results/training").glob("*/config.json")):
    subprocess.run([
        sys.executable, "train.py", "--config", config,
        "--output-dir", Path("outputs") / config.parent.name,
    ], check=True)
```

六组 `best.pt` 和数据就绪后，执行 `python reproduce.py --runs outputs --data-dir data`。结果在 `outputs/replay`，不会改动已收录的记录。计算节点没有 Matplotlib 时加 `--tables-only`，之后可在其他环境执行 `python analyze.py --root outputs/replay --out outputs/replay`。

## 核对结果时有一张图的差距

原版 ResNet-18 历史测试记录是 84.33%，本次在 CPU、GPU 均为 84.34%。原始逐图预测没有留存，只能确认正确总数相差 1，无法定位具体样本或确定原因。其余五组 Top-1 和全部六组 Top-5 都与历史记录相符。文中的平移统计全部以这次复测的原图预测为基准。
