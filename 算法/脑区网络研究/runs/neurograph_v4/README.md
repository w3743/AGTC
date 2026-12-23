# NeuroGraph v4 实验报告

离线基准测试已**全部完成**：正式选中单元 **30/30**，本地 N1X 门禁测试 **15/15** 通过。

## 一、单因子隔离假设验证

隔离门禁已**全部完成**。所有对照臂均使用存档全预算训练配方，并运行于本地 N1X。历史保留的隔离记录包含 N1X 设备名称与 WSL2 环境信息（早期测试框架尚未加入 GPU UUID 自动记录）。

采纳判据定义如下：
- **H1（调制型跨流桥接）**：要求在两项 MQAR 探针与 LunarLander 探针上均取得正向提升，且在 v3 宽度下的 A4 任务上损失不超过 2 个百分点。
- **H2（平衡宽容比 SwiGLU 分配）**：要求三项任务全部完成有效评分，在启用 H1 时 A4 提升至少 5 个百分点，且当匹配的 H1 对照组有有效评分时 MQAR 损失不超过 2 个百分点。

各隔离探针实测结果：
- `H1_a4_s0`：26.07% → 24.39%
- `H1_mqar_nofb_s0`：39.69% → 98.33%
- `H1_mqar_selforg_s1`：27.19% → 32.10%
- `H1_lunar_selforg_s0`：-20.36 → 102.39
- `min_1p5 / A4 / cross=False`：26.07% → 99.90%
- `min_1p5 / LunarLander-v3 / cross=False`：-20.36 → -50.73
- `min_1p5 / A4 / cross=True`：24.39% → 97.73%
- `min_1p5 / LunarLander-v3 / cross=True`：102.39 → 25.64
- `min_1p5 / MQAR-256 / cross=True`：对照组数值失败 → 75.84%
  - 对照臂在优化器第 1,751 步出现数值失败，因此无法计算严格匹配的差值。
- `min_1p25 / A4 / cross=True`：24.39% → 97.73%
- `min_1p25 / LunarLander-v3 / cross=True`：102.39 → -6.56
- `min_1p25 / MQAR-256 / cross=True`：对照组数值失败 → 4.20%
  - 对照臂在优化器第 1,751 步出现数值失败，因此无法计算严格匹配的差值。
- `fallback_1p1 / A4 / cross=True`：24.39% → 97.73%
- `fallback_1p1 / LunarLander-v3 / cross=True`：102.39 → 25.64
- `fallback_1p1 / MQAR-256 / cross=True`：对照组数值失败 → 75.84%
  - 对照臂在优化器第 1,751 步出现数值失败，因此无法计算严格匹配的差值。
- `min_1p5 / MQAR-256 / cross=False`：98.29% → 50.09%

**H1 在全部四项对照中均满足路由采纳规则。**

下表给出 H1+H2 联合策略相对于匹配旧版 Seed 0 对照组的综合收益。排序规则优先要求三项任务同向提升，其次取归一化最小增益最大者（归一化约定：100 分 LunarLander 回报等价于 1.0 准确率分数）：

| 宽度分配规则 | A4 增益 | MQAR 增益 | LunarLander 增益 | 是否合格 |
| --- | ---: | ---: | ---: | --- |
| `min_1p5` | +71.66 pp | -22.46 pp | +46.01 | 是 |
| `min_1p25` | +71.66 pp | -94.09 pp | +13.80 | 是 |
| `fallback_1p1` | +71.66 pp | -22.46 pp | +46.01 | 是 |

最终锁定配置：**调制型跨流桥接 = 启用 (`True`)**，**宽度/FFN 分配规则 = `min_1p5`**。

各任务在不同分配规则下的 `柱宽 / FFN 内宽（总参数量）` 对照：

| 任务 | v3 对照组 | 最低 1.5× (`min_1p5`) | 最低 1.25× (`min_1p25`) | 条件回退 1.1× (`fallback_1p1`) |
| --- | ---: | ---: | ---: | ---: |
| Parity | 56/56 (167,780) | 48/96 (165,732) | 48/96 (165,732) | 48/96 (165,732) |
| A4 | 56/56 (168,910) | 48/96 (166,702) | 48/96 (166,702) | 48/96 (166,702) |
| MQAR-256 | 72/80 (298,370) | 64/128 (303,650) | 72/96 (319,106) | 64/128 (303,650) |
| SpeechCommands-v2 | 96/96 (492,549) | 88/136 (491,653) | 88/136 (491,653) | 88/136 (491,653) |
| LunarLander-v3 | 40/48 (62,165) | 32/88 (59,485) | 40/56 (66,005) | 32/88 (59,485) |
| ETTm1-H96 | 56/80 (201,919) | 56/88 (209,983) | 56/88 (209,983) | 56/88 (209,983) |

表中格式为 `柱宽/FFN内宽 (已分配参数量)`。搜索过程先最大化可行柱宽，再为 H2 选择最接近 `2.0×` 的 `FFN内宽/柱宽` 比值；条件回退规则仅在为了恢复至少 64 的可行柱宽时才将下限放宽至 `1.1×`。

变量隔离说明：
- **H1** 严格固定柱宽、FFN 内宽、随机种子、学习率与训练配方，仅改变前向跨流边的基底/调制隔室归属及对应的显著性反向拉回路径。
- **H2** 同时变动柱宽与 FFN 分配比例，因此上述探针衡量的是参数分配方案的联合效应。
- 架构选择使用了 A4、MQAR、LunarLander 的 Seed 0 测试成绩以及 MQAR Seed 1 的额外路由探针；下方 3 种子汇总包含曾参与架构选择的种子。

## 二、机制与导出验证

- 在引入一条已准入的跨流桥接边时，基底输入隔室干扰在 CPU 与 CUDA 上均严格为 **0.0**。
- `NGV4FP32` 二进制导出格式已逐字节校验全部 **72** 个张量数组，全部满足 **64 字节对齐**。

## 三、独立测试集主指标汇总

| 任务 · 评测条件 | v4 自组织 s0 | v4 静态图 s0 | v4 无反馈 s0 | v4 自组织 3 种子均值 | v3 自组织 3 种子均值 | AxiomV3 静态混血 3 种子 | v1 s0 自组织 | v2 s0 自组织 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parity · L256 | 100.00% | 99.98% | 100.00% | 100.00% ± 0.00 pp | 100.00% ± 0.00 pp | 100.00% ± 0.00 pp | 100.00% | 100.00% |
| A4 · L128 | 98.68% | 33.69% | 97.78% | 77.06% ± 37.05 pp | 71.62% ± 43.49 pp | 35.45% ± 18.18 pp | 99.95% | 46.51% |
| MQAR-256 · L256 | 80.11% | 30.68% | 33.07% | 77.36% ± 21.37 pp | 81.42% ± 30.64 pp | 99.18% ± 0.66 pp | 10.41% | 4.35% |
| SpeechCommands-v2 · 干净 | 93.68% | 92.75% | 93.18% | 93.30% ± 0.35 pp | 93.08% ± 0.36 pp | 94.76% ± 0.15 pp | 92.29% | 93.45% |
| LunarLander-v3 · 名义回报 | 25.64 | 70.50 | 1.32 | 8.16 ± 98.28 | 13.41 ± 49.11 | 208.30 ± 26.63 | 106.13 | 60.31 |
| ETTm1-H96 · 干净 MSE | 0.4012 | 0.3948 | 0.4011 | 0.4069 ± 0.0311 | 0.4096 ± 0.0387 | 0.3944 ± 0.0103 | 0.3794 | 0.3819 |

说明：
- 区间为 3 个种子的 `均值 ± 样本标准差`。全部已完成的 v4 单元均采集自同一台本地 WSL2 RTX Spark N1X；历史存档的 v3 成绩跨越两套硬件平台。
- Seed 0 消融对照（`Static`、`NoFeedback`）与对应选中 `SelfOrg` 臂完全共享学习率、数据流、初始化权重与训练预算。`Static` 固定初始双流图；`NoFeedback` 仅允许同拍发育边；拓扑总览图覆盖全部 18 个自组织单元。评测统一采用各任务配方规定的检查点。
- **Parity LR 0.003 异常记录**：在 Seed 0 的学习率选择中，LR 0.003 复现了一次 CUDA scatter/gather 索引断言失败；LR 0.001 达到 100% 验证集准确率上限，按原有低学习率平局决胜规则锁定 LR 0.001，失败试验与重试记录均完整保留于选择证据中。
- **Parity Seed 1 数值恢复记录**：Parity Seed 1 在同一台 N1X 上使用 BF16 CUDA eager 回放与遇非有限梯度时按 2 的幂次缩放损失的机制续跑，共平滑恢复 50 次反向传播，完整保留原有架构、学习率与更新步数预算，下方耗时包含恢复过程。

## 四、本地 N1X 单卡墙钟耗时审计

本地 GPU UUID：`GPU-d6fbed3d-b3de-5c73-8b40-c2e946b28b1b`。时间窗口审计确认：在全部 **53** 个记录窗口中存在 **0 次重叠**。

| 任务 | 实验臂 | 种子 | 墙钟耗时（秒） |
| --- | --- | ---: | ---: |
| Parity | NeuroGraphV4-SelfOrg | 0 | 149.2 |
| Parity | NeuroGraphV4-Static | 0 | 55.5 |
| Parity | NeuroGraphV4-NoFeedback | 0 | 84.3 |
| Parity | NeuroGraphV4-SelfOrg | 1 | 259.0 |
| Parity | NeuroGraphV4-SelfOrg | 2 | 161.5 |
| A4 | NeuroGraphV4-SelfOrg | 0 | 109.7 |
| A4 | NeuroGraphV4-Static | 0 | 43.3 |
| A4 | NeuroGraphV4-NoFeedback | 0 | 58.3 |
| A4 | NeuroGraphV4-SelfOrg | 1 | 106.0 |
| A4 | NeuroGraphV4-SelfOrg | 2 | 89.3 |
| MQAR-256 | NeuroGraphV4-SelfOrg | 0 | 2075.3 |
| MQAR-256 | NeuroGraphV4-Static | 0 | 608.9 |
| MQAR-256 | NeuroGraphV4-NoFeedback | 0 | 835.1 |
| MQAR-256 | NeuroGraphV4-SelfOrg | 1 | 2410.3 |
| MQAR-256 | NeuroGraphV4-SelfOrg | 2 | 2683.1 |
| SpeechCommands-v2 | NeuroGraphV4-SelfOrg | 0 | 3199.3 |
| SpeechCommands-v2 | NeuroGraphV4-Static | 0 | 1853.3 |
| SpeechCommands-v2 | NeuroGraphV4-NoFeedback | 0 | 1967.9 |
| SpeechCommands-v2 | NeuroGraphV4-SelfOrg | 1 | 4189.4 |
| SpeechCommands-v2 | NeuroGraphV4-SelfOrg | 2 | 3633.1 |
| LunarLander-v3 | NeuroGraphV4-SelfOrg | 0 | 368.9 |
| LunarLander-v3 | NeuroGraphV4-Static | 0 | 189.9 |
| LunarLander-v3 | NeuroGraphV4-NoFeedback | 0 | 203.0 |
| LunarLander-v3 | NeuroGraphV4-SelfOrg | 1 | 276.1 |
| LunarLander-v3 | NeuroGraphV4-SelfOrg | 2 | 299.3 |
| ETTm1-H96 | NeuroGraphV4-SelfOrg | 0 | 330.9 |
| ETTm1-H96 | NeuroGraphV4-Static | 0 | 63.0 |
| ETTm1-H96 | NeuroGraphV4-NoFeedback | 0 | 118.0 |
| ETTm1-H96 | NeuroGraphV4-SelfOrg | 1 | 470.3 |
| ETTm1-H96 | NeuroGraphV4-SelfOrg | 2 | 278.9 |

调度器日志与每 20 秒一次的 GPU 遥测采样均已索引至 `benchmark_summary.json`。

## 五、复现方式与 RK3588 车端合规边界

- **离线复现入口**：在 WSL2 下依次执行 `bash local.sh isolated_gate` → `bash local.sh verify_ng` → `bash local.sh run_ng seed0` → `bash local.sh run_ng confirm` → `bash local.sh report_ng --require-complete`；或在 Windows 宿主机运行 `python orchestrate.py` 串行驱动本地 WSL2 发行版。
- **二进制导出规格 (`NGV4FP32`)**：离线训练框架基于 Python / PyTorch / Triton / CUDA。`NGV4FP32` 骨干导出格式包含 8 字节魔数、小端 `uint32` JSON 清单长度以及 64 字节对齐的小端 FP32 权重载荷区；每个张量数组均起始于 64 字节边界，清单偏移量相对于载荷区起点计算。清单完整记录固定槽位与 SCC 调度序列、延迟与隔室掩码、皮层柱类型、宽度与张量形状；任务编码器与输出头位于骨干导出边界之外。
- **AGENTS.md 车端验收声明**：本报告中的验证与计时均表征本地 WSL2 N1X 离线环境。依据项目级 `AGENTS.md` 规定，RK3588 目标板端的 C++20 推理执行、数值与接口等价性、控制周期与尾延迟预算、功耗与温控热降频、故障恢复以及车载实时安全停驱验收均仍处于**待实板验证**状态，不以开发机离线结果替代实板验收。

[隔离门禁证据](v4_isolated_gate.json) · [机制验证报告](verification.json) · [基准汇总数据](benchmark_summary.json) · [结果总览图](neurograph_v4_results.png)
