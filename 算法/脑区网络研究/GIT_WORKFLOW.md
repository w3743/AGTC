# 脑区网络研究 Git 与双卡协同工作流

## 一、统一仓库与分支规范

1. **单一主仓**：所有研究代码、报告与可复用离线缓存均集中于 `C:\pinoeer\AGTC`（主研分支 `brain/main`）。此前分散的 `AGTC-wt-5070ti`、`AGTC-wt-n1x`、`AGTC-wt-scale16` 已完整合并归并，不再维护多份重复克隆或独立的 `.git`。
2. **里程碑标签**：关键成果通过不可变标签标定（均在 `brain/main` 祖先链内）：
   - `milestone/neurograph-v85`：8/8 `OrthoBench v1` 榜首单区基准
   - `milestone/scale16-v4`：预测误差 Sinkhorn 4 模态零标签 `0.9997 NMI`
   - `milestone/neurofield-v4`：125 行统一 `NeuroField v4` 五维几何均值 `81.54`
   - `milestone/neurofield-scale16`：`NeuroField` + `Scale-16` 双主线融合（`1.0000 NMI` / `3.75×` 加速）
3. **开发方式**：新架构实验直接从 `brain/main` 开短周期实验分支 `brain/exp-*`（或在 `C:\pinoeer\AGTC` 原位验证并在达标后合并回 `brain/main`）；未来启动 RK3588 实板集成时从选定架构切出 `brain/vehicle-rk3588` 分支并按 [AGENTS.md](../../AGENTS.md) 逐项过门禁。

---

## 二、双卡两段式极速迭代协议

本地 N1X 运行环境位于 WSL2 下的 `/mnt/c/pinoeer/AGTC/算法/脑区网络研究`；远程 RTX 5070 Ti（`192.168.5.26`）通过 SSH 打包投递至 `D:\agtc_runner`（只读复用本地缓存数据集，算完仅回传代码、报告与紧凑结果）。

- **阶段 A｜极速并筛（目标 ~12–15 分钟/代）**：
  - **RTX 5070 Ti**：承担高算力吞吐项（`MQAR-256`、`Patch-CIFAR-10`、`ETTm1-H96` 单种子 + 机制探针）；
  - **本地 N1X**：并行承担轻算力与高方差项（`A4`、`Parity`、`LunarLander-v3` 3 种子）。
  - 未达晋级阈值则直接分析日志快速迭代下一版，不浪费整机算力生成全套报告。
- **阶段 B｜冠军正式验收（目标 ~25–30 分钟）**：
  - 仅在阶段 A 五项全绿时，双卡并发补齐全部 3 种子（`0, 1, 2`）、FP32 前向/全参数梯度等价门禁、中文 Markdown 报告及高清四联图（`Microsoft YaHei` + `python -W error`）。

---

## 三、文件入库与追溯红线

- **允许入库路径**：限定在 `算法/脑区网络研究/` 内，仅追踪源码（`.py/.c/.cpp/.h/.hpp/.sh/.ps1`）、各实验 `runs/**/README.md`、图表 `.png`（严格走 Git LFS）与经过审查的紧凑 JSON（单个文件严格 **`< 2 MB`**）。
- **严禁入库文件**：权重与检查点（`.pt/.pth/.ckpt/.onnx/.safetensors`）、大型数组（`.npy/.npz`）、原生编译产物（`.exe/.dll/.so/.o/.a` 与无后缀可执行文件）、日志（`.log`）、压缩包（`.7z/.zip/.tar`）与离线数据集均留在本地 `.cache/` 或设备本地，严禁提交进 Git。
- **可复用离线缓存位置**：统一集中于主仓根目录 `C:\pinoeer\AGTC\.cache\`（含 `ortho_bench`、`axiomnet_public_suite_v1/data`、`axiomnet_v2/deps` 与 `public_bench_venv`），供本地实验直接调用。
- **提交前例行自检**：每次提交前须确认 `git lfs version` 正常、无残留 `dev/` 临时目录、无断链与超限 JSON，并在报告中完整记录基线 SHA、目标硬件/软件版本与离线边界说明（见 [ARCHITECTURE_DECISION.md](ARCHITECTURE_DECISION.md)）。
