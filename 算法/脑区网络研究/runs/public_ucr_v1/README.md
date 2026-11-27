# FreeTopo 公开序列分类对照

四个公开任务均从随机权重训练。主比较在 ARM64 CPU 上使用训练种子 0、1、2。RTX 5070 Ti Laptop 独立复跑种子 0。两台各自使用相同的官方数据划分、批次索引和模型配置。

## 测试结果

准确率单位为 %。CPU 表中每个种子等权，± 为三个种子间的总体标准差。所有种子共享测试集。

**本机 CPU 测试准确率**

| 数据集 | 动态 FreeTopo | 固定 K=4 | MambaSSM | Causal Transformer |
| --- | --- | --- | --- | --- |
| ECG200 | 68.0 ± 5.7 | 66.7 ± 3.8 | 69.7 ± 4.2 | 72.3 ± 7.0 |
| GunPoint | 81.3 ± 6.7 | 84.4 ± 1.7 | 86.2 ± 5.6 | 80.9 ± 5.8 |
| SyntheticControl | 78.2 ± 5.5 | 83.3 ± 7.8 | 92.4 ± 1.9 | 81.6 ± 6.4 |
| Optdigits | 75.0 ± 2.3 | 73.4 ± 0.4 | 85.3 ± 3.4 | 86.7 ± 2.2 |

**本机 CPU 平衡准确率**（逐类别召回率的算术平均，再对种子取平均）

| 数据集 | 动态 FreeTopo | 固定 K=4 | MambaSSM | Causal Transformer |
| --- | --- | --- | --- | --- |
| ECG200 | 58.0 | 55.9 | 62.1 | 66.0 |
| GunPoint | 81.3 | 84.4 | 86.3 | 81.1 |
| SyntheticControl | 78.2 | 83.3 | 92.4 | 81.6 |
| Optdigits | 74.9 | 73.3 | 85.3 | 86.7 |

**种子 0 跨主机复跑**（每格为 CPU / CUDA 测试准确率）

| 数据集 | 动态 FreeTopo | 固定 K=4 | MambaSSM | Causal Transformer |
| --- | --- | --- | --- | --- |
| ECG200 | 64.0 / 70.0 | 72.0 / 76.0 | 71.0 / 71.0 | 63.0 / 63.0 |
| GunPoint | 72.0 / 79.3 | 86.7 / 83.3 | 81.3 / 76.0 | 74.7 / 74.7 |
| SyntheticControl | 78.7 / 78.0 | 90.0 / 84.7 | 94.7 / 94.7 | 72.7 / 72.7 |
| Optdigits | 76.3 / 76.1 | 73.2 / 73.4 | 89.8 / 89.8 | 88.8 / 88.8 |

**数据划分和预算**

| 数据集 | 拟合 / 验证 / 官方测试 | 每例序列步数 | 训练更新 | 四模型参数范围 | 动态模型实测平均 K（CPU 三种子） |
| --- | --- | --- | --- | --- | --- |
| ECG200 | 80 / 20 / 100 | 16 | 96 | 35464–35672 | 4.5 |
| GunPoint | 40 / 10 / 150 | 25 | 96 | 35464–35672 | 4.3 |
| SyntheticControl | 240 / 60 / 300 | 10 | 96 | 35868–36237 | 4.6 |
| Optdigits | 3060 / 763 / 1797 | 8 | 240 | 37402–37532 | 4.8 |

## 如何解读

在这套训练预算下，MambaSSM 在四项任务的 CPU 三种子平均准确率都高于动态 FreeTopo。控制图上的差距为 14.2 个百分点，手写数字上的差距为 10.3 个百分点。GunPoint 上动态 FreeTopo 与 Transformer 相差约 0.4 个百分点，小于两组各自的种子波动。

固定 K 在 GunPoint 和控制图上优于动态 K，动态 K 在 ECG200 和手写数字上的平均准确率略高。四项任务中动态版平均唤醒 4.3–4.8 个模块，固定版每步 4 个。两种 FreeTopo 在手写数字上均落后于两种现代基线，单靠切换 K 无法解释该任务的差距。

ECG200 的 100 个测试样本中有 64 个属于多数类。动态模型的 CPU 种子 0 和 1 都将全部样本判为多数类。GunPoint 的验证集只有 10 例。表中小差值需要结合种子波动和逐类结果阅读。各组原始 JSON 保留四次验证记录、所选更新步、测试集混淆矩阵、参数量和模型文件哈希。

## 实验口径

- UCR 数据保留官方 TRAIN/TEST，心电、手臂动作和合成控制图各用原始时间顺序，每 6 个连续采样点作为一步。UCI Optdigits 以 8×8 特征图每行作为一步，官方训练和测试来自不同书写者。四组模型看到的输入完全相同。数据归档均做 SHA-256 校验。[UCR 数据目录](https://www.timeseriesclassification.com/dataset.php) · [UCI Optdigits](https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits)
- 从官方训练集中用固定种子 731202 按类别抽约 20% 作验证。归一化只用拟合集计算的一个均值和标准差。每组在四个固定更新点比较验证准确率，并列取最早。仅用选中的权重评估该组官方测试集。
- 四组均用可学习线性输入映射、逐步因果推理、时间平均分类 logits 与下一输入块预测。训练使用分类交叉熵加 0.1 倍下一块预测 MSE，两个 FreeTopo 另有 0.1 倍各自路由正则。AdamW 学习率 0.001、权重衰减 0.01、梯度范数上限 1，批量 32，有放回抽样。未做逐架构超参搜索。
- FreeTopo 使用 16 个模块、每模块宽 12、秩 4，启用输入 EMA、块快权重、预测误差反馈和有符号图。动态版允许 K=2–8，目标 4。固定版 K=4，仍动态选择模块身份。车辆专用的全局调制关闭。所有网络都从头学习分类读出并共享同种形式的辅助任务。
- Causal Transformer 使用仓库中的两层因果注意力、RoPE、RMSNorm、SwiGLU。MambaSSM 使用仓库中的两层选择性状态空间基线，没有原版 Mamba 的局部因果卷积。结论适用于此实现和预算。[仓库基线](../../baselines.py) · [Mamba 作者实现](https://github.com/state-spaces/mamba)
- UCR 的 GunPoint 与 SyntheticControl 本机结果在加入 UCI 读取逻辑之前产生。两版对 UCR 均使用相同的 6 点分块、96 次更新与验证规则，核心模型哈希一致。每个运行的 JSON 保留实际脚本版本哈希。
- 参数量、梯度更新数和数据预算在每个任务内匹配。训练使用参考实现，未匹配 FLOPs 或实测时延。这些任务只评估小规模序列分类，最长 25 个模型时间步；长上下文、语言建模和车载实时性需要各自的测试。

## 复现

在脑区网络研究目录、安装 NumPy 和 PyTorch 的环境中运行以下命令。脚本会下载并验证公开数据。CPU 实验使用 2.14.1+cpu，CUDA 实验使用 2.14.1+cu130。

```text
python public_sequence_bench.py --device cpu --threads 2 --seeds 0 1 2 --out runs/public_ucr_repro_cpu
python public_sequence_bench.py --device cuda --threads 2 --seeds 0 --out runs/public_ucr_repro_cuda
```

[评测脚本](../../public_sequence_bench.py) · [远端 GPU 原始记录](gpu_seed0/)
