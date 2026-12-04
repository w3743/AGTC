# 架构决策总览（`brain/main`）

本仓库脑区网络研究线已完成多仓合一，统一收敛至主仓 `C:\pinoeer\AGTC` 的 `brain/main` 分支。当前明确维护三条经完整实测验证的核心技术轨道与历史里程碑：

---

## 一、单区通用标杆冠军：`NeuroGraph v8.5`（8/8 `OrthoBench v1` 榜首）

- **定位**：当前全库 8/8 `OrthoBench v1` 正交基准综合排名第 1 的单区皮层微柱基准架构，具备完整的 PyTorch 训练验证与 ARM64 C++20 零动态分配运行时对照。
- **核心实测**：
  - **OrthoBench v1 8/8 几何均值**：**78.13**（五维子榜 **87.90**）；`A4 L128 = 100.00% ± 0.00%`、`Parity = 100%`、`MQAR-256 = 83.75%`、`SpeechCommands-v2 = 95.12% / 57.96%`、`Patch-CIFAR-10 = 79.19%`、`ETTm1 = 0.3928 / 0.5072`、`LunarLander-v3 = 225.89 ± 13.88`（历史最高）、`4-Regime Tour = 100.92`。
  - **实枝剪枝与原生一致性**：在 `ETTm1` 与 `CIFAR` 上自动将 3/3 支路剪枝至 `Delta=0`（视觉推理延时 `-40.4%`）；ARM64 C++20 `6/6` 等价通过（最大偏差 `5.96e-6`，20 万拍零堆分配，平均 p50 `16.87 µs`）。
- **报告与源码**：[NeuroGraph v8.5 报告](runs/neurograph_v85/README.md) · [OrthoBench v1 总榜](ortho_bench/README.md)（标签 `milestone/neurograph-v85`）

---

## 二、极简统一研究主线：`NeuroField`（当前推进至 `v4`，下阶段 `v5`）

- **定位**：面向“更少结构限制、零任务特判、极简统一骨干”的开创性架构探索——拆除了 `GRU + Delta + SwiGLU` 分叉、`C3→C1` 反馈特例、剪枝阈值与 `MotorCore` 专属分支，用单一方程（`READ → THINK → WRITE` 非线性快权重柱 + 多槽活体工作空间）统一覆盖符号、联想、视觉、时序与连续控制。
- **核心实测**：
  - **[NeuroField v4](runs/neurofield_v4/README.md)**（125 行核心模型，标签 `milestone/neurofield-v4`）：五维同预算几何均值 **81.54（第 2/10，仅次于 NeuroGraph v8.5）**，完整压制 `AxiomV3 (70.61)`、`GRU (32.96)`、`Mamba (22.42)`、`DeltaNet / Transformer (0.00)`；FP32 数值与全参数梯度门禁 `5/5` 通过（误差 `≤ 4.77e-7`）。
  - 各历史极值锚点已明确：`v1` 实现 `MQAR-256 = 99.98%`（快 `6×`）、`v2` 实现 `Patch-CIFAR-10 = 77.88%`、`v3` 实现 `ETTm1 = 0.3809 / 0.4784`、`v3.5` 实现 `LunarLander-v3 = 199.66` 与 `A4 L128 = 100.00%`（仅 `13.94s`，快 `v8.5` 达 `10.47×`）。
- **下一步聚焦（`NeuroField v5`）**：针对性解除 `mem_scale / down / layer_scale` 三重衰减，并为 4 槽工作空间引入多时间尺度门控积分与 2 波批处理，目标直接反超 `NeuroGraph v8.5` 登顶全库第 1。

---

## 三、多脑区零标签自组织主线：`Scale-16 v4` 与 `NeuroField-Scale16`

- **定位**：验证 16 柱皮层阵列如何在**完全无模态标签**的 4 模态混流训练下自发涌现功能专化脑区，并实现稀疏算力帕累托反超。
- **核心实测**：
  - **[Scale-16 v4（预测误差 Sinkhorn 丘脑竞争）](runs/neurograph_scale16_v4/README.md)**（标签 `milestone/scale16-v4`）：仅用 `25%` 激活算力（161K，与 `Dense-4` 相同），综合得分 **1.681** 反超 4 倍算力的 `Dense-16 (1.622)`；零标签脑区专化 **`NMI = 0.9997 / 0.9997 / 0.9991`**（`4/4` 近独占、0 死区），无边界流式切换锁定 **`192/192 (100%)`**。
  - **[NeuroField-Scale16](runs/neurofield_scale16/README.md)**（标签 `milestone/neurofield-scale16`）：将 `NeuroField` 并入 Sinkhorn 丘脑竞争，在 RTX 5070 Ti 上比 `Scale-16 v4` 提速 **3.75 倍**（`5.7 分钟/种子`），种子 1 达到严格满分 **`1.0000 NMI`**，`4/4` 全面击败同算力稠密基线（综合分 `1.806`）。

---

## 四、已归档早期里程碑（只读证据留存）

| 里程碑 | 核心贡献 | 交付报告 |
|---|---|---|
| **FreeTopo v1.1 + MemoryCurve v2** | C++20 零分配轻量片上生命周期运行时（220,680 字节静态内存，桌面 ARM64 p50 `3.9–4.1 µs`）与间距复习凋亡门控 | [freetopo_v1/README.md](freetopo_v1/README.md) · [memory_curve_apoptosis_v2/README.md](runs/memory_curve_apoptosis_v2/README.md) |
| **OmniTopo v1** | 选择性 SSM + 因果卷积 + 相对偏置注意力混合骨干与无扰 `BypassGuard` / NNLS 动力学叠加 | [runs/omnitopo_v1/README.md](runs/omnitopo_v1/README.md) |

---

## 五、部署与车端验收边界（[AGENTS.md](../../AGENTS.md)）

- 当前所有研究结果均源自**离线模型架构验证**（开发环境：本地 WSL2 ARM64 + NVIDIA RTX Spark N1X 与远程 NVIDIA RTX 5070 Ti）。
- 模型设计始终保持规整静态张量、无动态分支与零运行时脚本胶水依赖，以兼容未来面向 RK3588 的 C++ / Rust 原生车端推理与实时控制部署。
- **RK3588 实板验收待完成**：目标控制周期、截止时间、尾延迟/抖动上界、内存/功耗/热降频基线、真实传感器故障与独立安全停驱验证均待上车阶段补齐。
