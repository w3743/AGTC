# NeuroGraph FastCore

## 验收结果

**两项全预算精度目标达成，性能门禁未通过。** CUDA Graph 下的训练步实测为 0.93–2.38 倍，0/14 项达到 3.0 倍。即时执行实测为 1.34–4.45 倍。

实测环境为 ARM64 WSL2、RTX Spark N1X（sm_121）、PyTorch 2.14.1+cu130 与 Triton 3.8.0。FP32 计时和等价性验证均关闭 TF32。

### 种子 0 全预算训练

| 任务 | 预算 | v8.5 耗时 | FastCore 耗时 | 加速比 | v8.5 准确率 | FastCore 准确率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A4 | 1,200 步，L128 测试 | 164.0 秒 | 296.2 秒 | 0.55× | 100.00% | 100.00% |
| Patch-CIFAR-10 | 30 轮，50,000 张训练图、10,000 张测试图 | 904.9 秒 | 838.5 秒 | 1.08× | 79.35% | 79.43% |

A4 两次训练均记录了 16 次 CUDA Graph 捕获和 19 次硅基观测。A4 终态保留 4 根 Delta 支路，v8.5 存档为 3 根。CIFAR-10 两次训练终态均关闭 4 根 Delta 支路。FastCore 的全预算耗时包含本次运行的编译和验证，CIFAR-10 从数据载入完成后计时。

### 单个训练步

下表为双方都捕获 CUDA Graph 的中位数，单位毫秒。训练步含 AdamW 更新。

| 任务及 Delta 数 | 批量 × 长度 × 柱宽 × 前馈宽度 | FP32 v8.5 | FP32 FastCore | FP32 加速比 | 混合 BF16 v8.5 | 混合 BF16 FastCore | 混合 BF16 加速比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A4 Delta=4 | 128 × 32 × 48 × 96 | 75.46 | 40.36 | 1.87× | 33.29 | 35.46 | 0.94× |
| Patch-CIFAR-10 Delta=4 | 256 × 64 × 64 × 152 | 234.65 | 153.22 | 1.53× | 198.35 | 159.61 | 1.24× |
| Patch-CIFAR-10 Delta=0 | 256 × 64 × 64 × 152 | 135.13 | 86.80 | 1.56× | 96.18 | 103.75 | 0.93× |
| MQAR-256 Delta=2 | 64 × 256 × 64 × 128 | 251.11 | 181.78 | 1.38× | 266.79 | 153.89 | 1.73× |
| MQAR-256 Delta=4 | 64 × 256 × 64 × 128 | 411.69 | 270.91 | 1.52× | 423.07 | 200.39 | 2.11× |
| SpeechCommands-v2 Delta=4 | 64 × 160 × 80 × 176 | 342.23 | 185.29 | 1.85× | 339.81 | 182.15 | 1.87× |
| Scale-16 v2 Delta=4 | 64 × 128 × 48 × 96 | 220.17 | 110.66 | 1.99× | 209.26 | 87.99 | 2.38× |

MQAR-256 的 Delta=2 配置保留 C0 和 C1 的 Delta 支路。Scale-16 v2 采用 C0 到 C3 的四柱链和 C3 到 C1 的一拍反馈。

FastCore 仍按拍启动矩阵乘和状态更新。双方开启 CUDA Graph 后，节省 Python 调度带来的增益显著缩小。动态拓扑和活动支路变化还会触发编译或重新捕获，开销反映在全预算耗时中。

### FP32 数值等价性

前向最大绝对误差门限为 1e-4。完整参数梯度逐元素使用绝对容差 2e-6 和相对容差 2e-3，同时核对停用支路的梯度缺失状态。最大相对误差的分母下限为 1e-6。测试包含非单位支路包络，并核对输出、返回状态、输入梯度和全部参数梯度。

| 场景 | 输出最大绝对误差 | 状态最大绝对误差 | 梯度最大绝对误差 | 梯度最大相对误差 | 判定 |
| --- | ---: | ---: | ---: | ---: | --- |
| 全支路成环 | 7.15e-07 | 4.77e-07 | 1.26e-08 | 1.67e-03 | 通过 |
| 全支路随机重置 | 4.77e-07 | 4.77e-07 | 3.73e-09 | 1.36e-03 | 通过 |
| 仅GRU随机重置 | 7.15e-07 | 4.77e-07 | 7.45e-09 | 1.54e-03 | 通过 |
| 仅Delta随机重置 | 4.77e-07 | 4.77e-07 | 7.45e-09 | 1.73e-03 | 通过 |
| 纯DAG随机重置 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 通过 |
| 硅基观测随机重置 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 通过 |
| 宽度64随机重置 | 7.15e-07 | 7.15e-07 | 6.05e-09 | 1.22e-03 | 通过 |
| 宽度80随机重置 | 8.34e-07 | 5.96e-07 | 6.05e-09 | 8.45e-04 | 通过 |

![Patch-CIFAR-10 种子 0 的训练耗时和测试准确率](fastcore_speedup.png)

## 实现和边界

- 原图负责分解强连通分量、计算路由以及调度无环柱。FastCore 加速有环组的逐拍执行。每拍仍按原顺序处理当拍基底边和上一拍反馈边，状态沿用原模型的 GRU 隐状态、Delta 记忆、卷积尾和图输出缓存。
- TorchInductor 融合每拍的路由、归一化、门控等逐元素与规约计算。手写 Triton 核合并 Delta 头的 Q/K 归一化、带阻尼记忆更新、读出归一化和输出门控，反向重算头内中间量并计算解析梯度。QKV、Delta 门控和输出门控的线性投影共用一次矩阵乘法。
- 线性权重梯度使用整段激活和伴随梯度做批量矩阵乘法。FP32 的计算顺序因此存在舍入差异。混合 BF16 沿用 GRU 的 FP32 矩阵乘法和 FP32 Delta 状态，其他投影使用 BF16。整段权重梯度规约与原版逐拍累加的舍入顺序有差异。
- 当前版本用 Python 循环遍历时间步。训练时可由原有训练器捕获完整训练 CUDA Graph。图拓扑、活动支路、批量形状及精度会影响编译缓存。首轮编译、重连后重新捕获、保留硅基观测和评估均计入全预算训练口径。
- 当硅基控制器开启梯度观测时，调用原始成环路径保留原始支路贡献、边观测和钩子。无梯度和 CPU 路径同样沿用原图。支路开关控制算子是否执行，包络门控仍是设备张量。
- 本模块为开发机离线训练算子，不替代端侧 C++20 运行时，RK3588 实板验收待完成。

## 接入

```python
from runs.neurograph_fastcore.graph_runner import NeuroGraphFastCore

graph = NeuroGraphFastCore(width=48, inner=96).cuda()
graph.load_state_dict(v85_state_dict)
output, state = graph(features, state, reset)
```

继承 v8 图调度和标准规范柱的实验也可以把 `FastCoreMixin` 放在现有图类之前。使用与 `NeuroGraphV8._mix` 相同的基底和反馈混合规则。训练接口支持一阶参数、输入和状态梯度。CUDA Graph 使用原训练器按拓扑版本和输入形状预热与捕获。

## 复现

在本地 WSL 进入工作树根目录，使用 v8.5 已准备的 Python 环境和离线数据缓存。

```bash
root="$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$root/.cache/axiomnet_v2/deps"
cd "算法/脑区网络研究"
python="$root/.cache/public_bench_venv/bin/python"
"$python" -u -m runs.neurograph_fastcore.bench_and_verify verify
"$python" -u -m runs.neurograph_fastcore.bench_and_verify bench
"$python" -u -m runs.neurograph_fastcore.bench_and_verify bench --bf16
"$python" -u -m runs.neurograph_fastcore.bench_and_verify full
"$python" -W error -m runs.neurograph_fastcore.plot_report
```

单步计时采用固定随机输入和原图的真实工作负载形状，包含前向、损失、完整参数反向和 AdamW 更新。先预热两次，每种执行方式再丢弃前三次测量，使用 CUDA 事件记录后续 12 个样本并取中位数。原版训练使用 CUDA Graph，因此验收对照采用双方都捕获的结果。即时执行数据单独保留。全预算训练复用原版任务训练器和剪枝控制器，包含验证或测试。全预算基线取仓库中的 v8.5 种子 0 存档。

逐参数误差和原始计时样本见 [fastcore_summary.json](fastcore_summary.json)。图表使用同一测试集的各模型种子 0 存档与 FastCore 实测。
