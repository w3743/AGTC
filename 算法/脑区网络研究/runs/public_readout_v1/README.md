# FreeTopo 公开任务的训练预算与分类读出实验

训练种子为 0、1、2，各数据集沿用首轮拟合、验证、官方测试划分。手写数字、手臂动作和心电在本机 ARM64 CPU 上运行，控制图在远端 RTX 5070 Ti Laptop 上运行。每项的新旧结果均来自同一设备上的配对重训。

## 官方测试集

下表为三个训练种子的平均准确率。决策依据是验证集；这些公开测试集在首轮比较时已查看过。

| 任务 | 原方案 | 本轮方案 | 增益 | 验证集选择的改动 |
| --- | --- | --- | --- | --- |
| Optdigits | 75.0% | 87.0% | +12.0 个百分点 | 240 → 480 次更新，平均与末步各占一半 |
| SyntheticControl | 76.9% | 92.0% | +15.1 个百分点 | 96 → 192 次更新，保留全时序平均 |
| GunPoint | 81.3% | 86.4% | +5.1 个百分点 | 96 → 192 次更新，保留全时序平均 |
| ECG200 | 68.0% | 73.7% | +5.7 个百分点 | 96 次更新，根据训练类别频率加权，按验证集平衡准确率选模型 |

## 拆分训练预算与读出效果

验证准确率按预先固定的更新步数比较。末步读出使用 0.5 × 全时序平均分类分数 + 0.5 × 最后一步分类分数，不增加参数。

| 任务 | 平均 · 原预算 | 平均 · 双倍预算 | 平均与末步 · 原预算 | 平均与末步 · 双倍预算 |
| --- | --- | --- | --- | --- |
| Optdigits | 79.0% | 89.1% | 84.3% | 91.2% |
| SyntheticControl | 78.3% | 95.0% | 77.2% | 94.4% |
| GunPoint | 86.7% | 93.3% | 90.0% | 93.3% |

## 同预算现代基线

选取上一轮 CPU 主比较中对应任务表现居首的基线，同样尝试两个读出、两个预算并使用同一验证选择规则。表中为双倍预算下的官方测试准确率。

| 任务 | 动态 FreeTopo | 对照模型 | 对照准确率 | 相差（FreeTopo 减对照） |
| --- | --- | --- | --- | --- |
| Optdigits | 87.0% | transformer | 94.3% | -7.3 个百分点 |
| SyntheticControl | 92.0% | mamba | 97.2% | -5.2 个百分点 |

## 心电少数类

平衡准确率是两个类别召回率的算术平均。原方案和所选方案的三种子平均分别为 58.0% 和 76.8%。每种子测试集有 36 个少数类样本，原方案分别识别 [0, 0, 24] 个，新方案分别识别 [29, 32, 34] 个。多数类召回存在相应取舍，逐类混淆矩阵见 [ECG200.json](ECG200.json)。

## 复现方法

- 手写数字、控制图和手臂动作保持相同权重初始化、同种子采样序列和原损失。原方案复现旧协议，从前四次验证中按准确率选权重，并列取最早。新方案统一取双倍预算的末步，在该步按三个种子的验证正确数总和选择读出，并列沿用原读出。测试评估在选定之后进行。可在逐次验证表中单独比较同读出、同预算效果。
- 心电保持 96 次更新和原读出。对普通交叉熵与逆类别频率加权交叉熵，分别按验证平衡准确率选权重，并列选交叉熵较低者；再用三种子的验证平衡准确率选方案。原始对照仍使用验证准确率并列取最早。
- GunPoint 只有 10 个验证样本，ECG200 只有 20 个。三种子使用相同验证集和测试集，结果反映这组公开划分。

[训练与读出脚本](../../public_sequence_readout.py) · [心电脚本](../../public_ecg_selection.py) · [首轮基准](../public_ucr_v1/README.md)

在脑区网络研究目录中运行，例如

```text
python public_sequence_readout.py --dataset Optdigits --device cpu --cache DATA_DIR --out runs/repro_readout
python public_sequence_readout.py --dataset Optdigits --model transformer --device cpu --cache DATA_DIR --out runs/repro_readout
python public_sequence_readout.py --dataset SyntheticControl --device cuda --cache DATA_DIR --out runs/repro_readout
python public_sequence_readout.py --dataset SyntheticControl --model mamba --device cuda --cache DATA_DIR --out runs/repro_readout
python public_sequence_readout.py --dataset GunPoint --device cpu --cache DATA_DIR --out runs/repro_readout
python public_ecg_selection.py
```

原始记录分别在 [手写数字](Optdigits.json)、[控制图](SyntheticControl.json)、[手臂动作](GunPoint.json)、[Transformer](Optdigits_transformer.json)、[MambaSSM](SyntheticControl_mamba.json) 中。
