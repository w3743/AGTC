# 脑区网络研究（AGTC）

> **当前唯一主线**：攻克极简、无任务特判、静态张量兼容的统一快权重活体工作空间架构 **`NeuroField`**（单区反超 `NeuroGraph v8.5`，多区融合 `Scale-16` 零标签脑区涌现）。
> **部署边界**：当前阶段聚焦离线模型架构设计（本地 N1X + 远程 RTX 5070 Ti 双机并行）；遵循 [AGENTS.md](../../AGENTS.md)，保持静态张量与无动态分支设计以兼容未来 C++/Rust 车端部署，**RK3588 实板验收待完成**。

---

## 一、核心主线与当前标杆

### 1. 单区通用架构（五维正交同预算）

| 角色 | 架构 | 核心代码 | 五维几何均值 | A4 L128 | MQAR-256 L512 | Patch-CIFAR-10 | ETTm1（干净 / 压力） | LunarLander-v3 | 报告 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **标杆冠军（#1）** | **NeuroGraph v8.5** | `runs/neurograph_v85/` | **87.90**（8/8 榜 **78.13**） | **100.00%** | 83.75% | **79.19%** | 0.393 / 0.507 | **225.89** | [README](runs/neurograph_v85/README.md) |
| **当前主线（#2）** | **NeuroField v4** | `runs/neurofield_v4/model.py`（125 行） | **81.54** | 99.99% | 82.77% | 76.14% | 0.389 / 0.486 | 129.47 | [README](runs/neurofield_v4/README.md) |
| 速度/联想极值参考 | NeuroField v1 / v3.5 | `runs/neurofield_v1/` · `v35/` | 46.49（v3.5） | **100.00%**（13.9s） | **99.98%**（v1） | 77.88%（v2） | **0.385 / 0.478**（v3.5） | 199.66（v3.5） | [v1](runs/neurofield_v1/README.md) · [v3.5](runs/neurofield_v35/README.md) |
| 主流基线对照 | AxiomV3 / GRU / Mamba / DeltaNet / Transformer | `ortho_bench/` | 70.61 / 32.96 / 22.42 / 0 / 0 | 35.4% / 51.7% / 9.0% / 7.8% / 8.1% | 99.2% / 1.5% / 13.0% / 100.0% / 97.8% | 78.5% / 79.6% / 80.0% / 76.5% / 77.8% | 0.394 / 0.380 / 0.388 / 0.415 / 0.407 | 208.3 / 179.9 / 187.9 / 192.0 / 204.3 | [spec.json](ortho_bench/spec.json) |

### 2. 多脑区零标签自组织（4 模态 16 柱）

| 架构 | 激活算力 | 综合分（Dense-4 = 1.000） | 零标签脑区 NMI | 单种子耗时（RTX 5070 Ti） | 报告 |
|---|---:|---:|---:|---:|---|
| **Scale-16 v4**（预测误差 Sinkhorn 丘脑竞争） | 25%（161K） | **1.681**（反超 4× 算力 Dense-16 `1.622`） | **0.9997**（4/4 独占） | 21.4 分钟 | [README](runs/neurograph_scale16_v4/README.md) |
| **NeuroField-Scale16**（双主线融合） | 25%（161K） | **1.806**（4/4 全胜 NF-Dense-4） | **0.9957–1.0000** | **5.7 分钟（快 3.75×）** | [README](runs/neurofield_scale16/README.md) |

---

## 二、下一代攻关焦点（`NeuroField v5`）

已由 `v1–v4` 逐行对照精准锁定 3 个根因，后续迭代只盯这 3 件事，不旁逸斜出：
1. **解除记忆三重衰减**：恢复 `mem_scale = 1.0`、`layer_scale = 1.0`、`down = 1/sqrt(waves * inner)`，夺回 `MQAR-256 ≥ 99.5%` 与 `Patch-CIFAR-10 ≥ 78.5%`。
2. **多时间尺度门控工作空间**：为 4 槽赋予多尺度持久偏置（覆盖 `1–60` 拍半衰期）与凸漏积分更新，根治 4 拍失忆导致的 `LunarLander-v3` 跨种子抖动，冲刺 `≥ 210` 且方差收敛。
3. **恢复 2 波并行高吞吐**：保持 `2×2` 批处理 `bmm`（较 `v4` 提速 **~2×**），并让最终获胜的 `v5` 骨干直接赋能 `NeuroField-Scale16 v2`。

---

## 三、双卡极速研发协议（提速 8–10×）

为避免每次架构尝试消耗 2 小时等待，严格执行**两段式双卡并行迭代**：

1. **阶段 A｜极速并筛（~12–15 分钟/轮）**：
   - **RTX 5070 Ti（`192.168.5.26`，`D:\agtc_runner`）**：运行重算力任务（`MQAR-256` + `Patch-CIFAR-10` + `ETTm1`，单种子 + 机制探针）；
   - **本地 N1X（`C:\pinoeer\AGTC`）**：同步运行轻算力与高方差任务（`A4` + `Parity` + `LunarLander-v3` 3 种子）；
   - 未达全线晋级门槛（`MQAR ≥ 99%`、`CIFAR ≥ 78.5%`、`A4 = 100%`、`ETTm1 ≤ 0.385/0.480`、`LunarLander ≥ 205`）则立即定位复盘并快速迭代下一版，不浪费算力出全套正式报告。
2. **阶段 B｜冠军正式验收（~25–30 分钟）**：
   - 仅阶段 A 全绿的候选架构，拆分为双卡并发补齐 3 种子（`0, 1, 2`）、FP32 数值与梯度门禁、中文报告与高清四联图，并记录提交 SHA 与对比基线。

---

## 四、目录与分支约定

- **统一主研分支**：`main`（已合并全部研发分支及原 `AGTC-wt-5070ti`、`AGTC-wt-n1x`、`AGTC-wt-scale16` 与 `NeuroGraph v8.5` / `Scale-16 v4` / `NeuroField v1–v4` / `NeuroField-Scale16`；可复用离线缓存集中于 `C:\pinoeer\AGTC\.cache`）。
- **活跃目录**：`runs/neurofield_*`、`runs/neurograph_scale16_v4`、`runs/neurograph_v85`、`ortho_bench/`。
- **历史归档目录（只读保留证据，不分散精力修改）**：`runs/axiomnet_*`、`runs/diff_routing_*`、`runs/neurograph_v1..v7`、`runs/neurograph_v9`、`runs/omnitopo_v1`、`runs/thousand_brains_*`、`freetopo_v1/`。
- **仓库卫生**：严禁提交 `.pt` / `.pth` / `.ckpt` / `.log` / 可执行文件及 `> 2 MB` JSON；图表统一 100% 中文 `Microsoft YaHei` 且以 `python -W error` 生成；Git 细节见 [GIT_WORKFLOW.md](GIT_WORKFLOW.md)。
