# 脑区网络研究（AGTC）

> **目录功能**：集中管理神经场/皮层微柱序列架构研究（`CGM`、`NeuroField`、`NeuroGraph`、`AxiomNet`、`OrthoBench`）与离线评测证据。
> **部署边界**：本目录 Python / Triton 实验均属于**离线研究**；任何车端运行时须遵循仓库级 [AGENTS.md](../../AGENTS.md#车载软件语言与性能约束) 以 C++/Rust 实现，**RK3588 实板端到端性能与验收状态为 TBD**。

---

## 一、当前活跃研究与最新审计（2026-12）

| 谱系 / 任务 | 目录与入口 | 核心内容与实测定位 | 状态 |
|---|---|---|---|
| **CGM v1（共动规范台面）** | [`runs/cgm_v1/`](runs/cgm_v1/CGM_REPORT.md) | `SO(4)^4 / SO(8)^2` 共动拉回扫描 + 闭环 Lie-Observer + 块对角 KDA 与 32-way Triton 核；Gate 1 全通过；`enwik8 2.5M` 中 `CGM-SO4+SWA = 1.6634 bpb @ 4096`（优于 `Mamba2`/`GDN-NegEig`/`v7.60`/`spin_assoc`/`YaRN-RoPE`），同时记录 `MQAR-256` 失效与 `A5/S5` 瓶颈 | **最新实测** |
| **独立审计与只读基线库** | [`runs/neurofield_audit/`](runs/neurofield_audit/AUDIT_REPORT.md) · [评测协议](runs/neurofield_audit/PROTOCOL.md) | `exp1–exp4` 统一公平基线、分层 Bootstrap 规范及 240 个受保护文件校验快照 | **只读受保护** |
| **NeuroField v5–v8 演进** | `runs/neurofield_v5/` ([model.py](runs/neurofield_v5/model.py) · [run_suite.py](runs/neurofield_v5/run_suite.py))<br>· [`runs/neurofield_v6/`](runs/neurofield_v6/REPORT.md)<br>· [`runs/neurofield_v7/`](runs/neurofield_v7/REPORT_v7.md)<br>· `runs/neurofield_v8/` ([v8_backbone.py](runs/neurofield_v8/v8_backbone.py) · [v8_verify.py](runs/neurofield_v8/v8_verify.py)) | 统一快权重工作空间后续多轮迭代、`WikiText-2` / `enwik8` 扩展实验与 Triton 核探索 | 阶段成果 / 受保护基线 |

---

## 二、统一评测套件与根目录工具

| 类别 | 文件 / 目录 | 说明 |
|---|---|---|
| **正交多维基准** | [`ortho_bench/`](ortho_bench/README.md) · [spec.json](ortho_bench/spec.json) | 8 维度标准评测集与 `AxiomV3 / GRU / Mamba / DeltaNet / Transformer` 对照基线 |
| **公开基准脚本** | [public_benchmark.py](public_benchmark.py) · [public_benchmark_models.py](public_benchmark_models.py) · [public_benchmark_tour.py](public_benchmark_tour.py) | 公开序列对照与 Tour 评测脚本 |
| **原生 C++20 离线对照** | `edge_adversarial_v1_*` · `edge_scale_v1_*` | 开发机 C++20 对照基准与世界环境头文件（非 RK3588 实板验收） |
| **决策与协作规范** | [ARCHITECTURE_DECISION.md](ARCHITECTURE_DECISION.md) · [GIT_WORKFLOW.md](GIT_WORKFLOW.md) | 主线历史里程碑决策记录与仓库分支/卫生约定 |

---

## 三、核心历史标杆（代表性基准与已验证指标）

| 角色 | 架构与入口 | 关键历史实测 | 状态 |
|---|---|---|---|
| **OrthoBench 单区标杆** | [`runs/neurograph_v85/`](runs/neurograph_v85/README.md) | 8/8 `OrthoBench v1` 几何均值 `78.13`（5 维子榜 `87.90`），`LunarLander-v3 = 225.89`，含 ARM64 C++20 零堆分配验证（只读受保护） | 历史标杆 |
| **NeuroField 早期代表** | [`runs/neurofield_v4/`](runs/neurofield_v4/README.md) | 125 行骨干，五维同预算 `81.54`；历史极值参考 [`v1`](runs/neurofield_v1/README.md) · [`v2`](runs/neurofield_v2/README.md) · [`v3`](runs/neurofield_v3/README.md) · [`v35`](runs/neurofield_v35/README.md) | 历史标杆 |
| **多脑区零标签自组织** | [`runs/neurograph_scale16_v4/`](runs/neurograph_scale16_v4/README.md) · [`runs/neurofield_scale16/`](runs/neurofield_scale16/README.md) | 4 模态 16 柱无标签丘脑竞争，`NMI` 最高达 `0.9997–1.0000` | 历史标杆 |

---

## 四、`runs/` 与专项子目录全量分类清单（按研究谱系）

为避免物理搬迁破坏已有基线哈希校验，保留全部 39 个 `runs/` 子目录原位，并按谱系归类如下：

1. **共动群架与审计主线（最新）**
   - [`cgm_v1`](runs/cgm_v1/CGM_REPORT.md) · [`neurofield_audit`](runs/neurofield_audit/AUDIT_REPORT.md)
2. **NeuroField 系列（v1 -> v8 与多区扩展）**
   - 早期演化：[`neurofield_v1`](runs/neurofield_v1/README.md) · [`neurofield_v2`](runs/neurofield_v2/README.md) · [`neurofield_v3`](runs/neurofield_v3/README.md) · [`neurofield_v35`](runs/neurofield_v35/README.md) · [`neurofield_v4`](runs/neurofield_v4/README.md) · [`neurofield_scale16`](runs/neurofield_scale16/README.md)
   - 后续演化与扩展：[`neurofield_v5`](runs/neurofield_v5/model.py) · [`neurofield_v6`](runs/neurofield_v6/REPORT.md) · [`neurofield_v7`](runs/neurofield_v7/REPORT_v7.md) · [`neurofield_v8`](runs/neurofield_v8/v8_backbone.py)
3. **NeuroGraph 系列（v1 -> v9、多区与边缘原型）**
   - 单区演化：[`neurograph_v1`](runs/neurograph_v1/README.md) · [`neurograph_v2`](runs/neurograph_v2/README.md) · [`neurograph_v3`](runs/neurograph_v3/README.md) · [`neurograph_v4`](runs/neurograph_v4/README.md) · [`neurograph_v5`](runs/neurograph_v5/README.md) · [`neurograph_v55`](runs/neurograph_v55/README.md) · [`neurograph_v6`](runs/neurograph_v6/README.md) · [`neurograph_v7`](runs/neurograph_v7/README.md) · [`neurograph_v8`](runs/neurograph_v8/README.md) · [`neurograph_v85`](runs/neurograph_v85/README.md) · [`neurograph_v9`](runs/neurograph_v9/README.md)
   - 多区 Scale-16：[`neurograph_scale16`](runs/neurograph_scale16/README.md) · [`neurograph_scale16_v2`](runs/neurograph_scale16_v2/README.md) · [`neurograph_scale16_v3`](runs/neurograph_scale16_v3/README.md) · [`neurograph_scale16_v4`](runs/neurograph_scale16_v4/README.md)
   - 控制与边缘运行时：[`neurograph_control_online`](runs/neurograph_control_online/README.md) · [`neurograph_fastcore`](runs/neurograph_fastcore/README.md) · [`neurograph_rk3588_edge`](runs/neurograph_rk3588_edge/README.md)
4. **AxiomNet 系列**
   - [`axiomnet_v1`](runs/axiomnet_v1/README.md)（[方法说明](runs/axiomnet_v1/METHODS.md)） · [`axiomnet_v2`](runs/axiomnet_v2/README.md) · [`axiomnet_v3`](runs/axiomnet_v3/README.md) · [`axiomnet_public_suite_v1`](runs/axiomnet_public_suite_v1/README.md)
5. **自拓扑、遗忘曲线与千脑理论探索（只读归档）**
   - [`freetopo_v1/`](freetopo_v1/README.md) · [`omnitopo_v1`](runs/omnitopo_v1/README.md) · [`memory_curve_apoptosis_v1`](runs/memory_curve_apoptosis_v1/README.md) · [`memory_curve_apoptosis_v2`](runs/memory_curve_apoptosis_v2/README.md) · [`thousand_brains_clean_v1`](runs/thousand_brains_clean_v1/README.md) · [`thousand_brains_v2`](runs/thousand_brains_v2/README.md)

---

## 五、受保护目录、仓库卫生与合规要求

- **受保护目录（严禁擅改）**：`runs/neurofield_v5`、`v6`、`v7`、`v8`、`ortho_bench`、`runs/axiomnet_public_suite_v1`、`runs/neurofield_audit`（共 240 个受保护文件，基准 SHA-256 为 `741aa88278fea3537e45da65a92e4118c2ef804171d8efb98bf4cc28d1eea1db`）。
- **仓库卫生**：严禁提交 `.pt` / `.pth` / `.ckpt` / `.log`、大体积构建产物及 `> 2 MB` JSON；本地可复用数据集与缓存统一放置于 `.cache/`（已忽略）。
- **车端交付边界**：本目录全部模型与基准属于离线研究阶段；任何计划部署上车的推理/控制代码须先按 [AGENTS.md](../../AGENTS.md) 完成 C++/Rust 原生重写与目标板实测，当前板端验收统一记为 **TBD**。
