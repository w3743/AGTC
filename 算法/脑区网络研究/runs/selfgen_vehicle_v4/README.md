# 履带车窄行闭环 × 发育式自生成拓扑 v4

**双批门禁尚未通过。正式评估保留 0/12 个模型与种子组合。**

训练与评估均为离线模拟。CUDA 训练使用 Windows 上的 WSL2 Ubuntu 26.04 和 NVIDIA RTX Spark N1X。ARM64 C++ 测量范围是桌面单线程模型推理步。RK3588 的控制周期、尾延迟限值、功耗温度、整车闭环和故障验收均待实车实测。

## Seed 0 开发集与配方

训练以 42 维原始传感器输入，完整展开 160 步。多数轨迹由当前策略闭环控制，每条轨迹逐帧查询教师并监督速度和差速转向。教师损失系数按计划退火至正下限。侧别和充电阶段头仅用于训练和离线探针。完整物理反向传播叠加净距势垒与目标到达损失。

v3 源码中，第 400 次更新结束的是离线教师轨迹阶段。之后的闭环目标仍对访问状态查询教师并计算动作模仿。v4 每次更新都引入策略闭环轨迹，并明确记录教师权重、混采比例和充电停靠优先级。

FreeTopo 构型 A 为 M=32、H=96、K=5，构型 B 为 M=16、H=128、K=3。发育组从约 27.5% 边启动，前半程只加边，新增边的有效权重和 Adam 动量清零，后半程冻结掩码。静态组与对应发育组最终总边数相同，从第一步使用均匀固定掩码。逻辑 MACs 统计稀疏推理路径，PyTorch 训练使用张量掩码。

![Seed 0 开发曲线](selfgen_vehicle_v4_training.png)

| 配方 | 模型 | 观测点 / 已跑 / 计划 | 安全到达 | 行内无碰撞 | 低电充满 | 首停正确 | 晚遮挡探针 | 原始数据 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| joint1 | DevGrow-MI-FreeTopo A | 520 / 520 / 520 | 6.8% (26/384) | 18.9% (53/281) | 87.7% (164/187) | 49.8% (104/209) | 87.6% (8580/9797) | [JSON](selfgen_vehicle_v4_joint1_devgrow_mi_freetopo_A_s0.json) |
| joint1 | DevGrow-MI-FreeTopo B | 325 / 520 / 520 | 1.6% (6/384) | 7.4% (16/216) | 24.1% (45/187) | 56.6% (86/152) | 73.1% (7163/9797) | [JSON](selfgen_vehicle_v4_joint1_devgrow_mi_freetopo_B_s0.json) |
| joint1 | Mamba Stable | 520 / 520 / 520 | 3.6% (14/384) | 8.5% (28/330) | 92.0% (172/187) | 45.8% (114/249) | 100.0% (9797/9797) | [JSON](selfgen_vehicle_v4_joint1_mamba_stable_baseline_s0.json) |
| joint2 | Mamba Stable | 640 / 720 / 720 | 3.1% (12/384) | 10.2% (34/334) | 61.5% (115/187) | 45.1% (110/244) | 87.5% (8574/9797) | [JSON](selfgen_vehicle_v4_joint2_mamba_stable_baseline_s0.json) |
| joint3 | Mamba Stable | 560 / 640 / 640 | 5.2% (20/384) | 30.4% (70/230) | 89.8% (168/187) | 47.1% (66/140) | 100.0% (9797/9797) | [JSON](selfgen_vehicle_v4_joint3_mamba_stable_baseline_s0.json) |

从每帧的 K 个硬选柱等概率取一柱，统计跨帧 H(柱)。条件熵为 log₂K，二者之差刻画路由选择随输入历史变化的程度。

| 配方 | 构型 | 更新 | H(柱) bit | 硬路由互信息 bit | 构型上限 bit |
| --- | --- | --- | --- | --- | --- |
| joint1 | A | 520 | 3.814 | 1.492 | 2.678 |
| joint1 | B | 325 | 2.929 | 1.344 | 2.415 |


| 配方 | 构型 | 生长次数 | 最后生长更新 | 隐层边 | 柱间边 | 最大探针前向跳变 |
| --- | --- | --- | --- | --- | --- | --- |
| joint1 | A | 7 | 260 | 73728 | 160 | 0.0 |
| joint1 | B | 7 | 260 | 65536 | 64 | 0.0 |

静态同预算掩码遍历得到每步逻辑 MAC 峰值 A **79,304**，B **65,920**。发育后的实测掩码成本见各原生核验记录。

[静态 MAC 枚举](selfgen_vehicle_v4_capacity.json)

首轮保留近壁、充电和选边的动作监督。第二轮加入入行前对齐、训练期相对位姿和配对转向监督。第三轮保留一部分完整教师锚定轨迹，并提高早期指令和配对转向权重。第二、三轮先对 Mamba 做独立双批筛查。两批达到全部门槛后才消耗计算资源扩跑 DevGrow。

## 教师与失败定位


| 场景 | 安全到达 | 行内无碰撞 | 低电充满 | 首停正确 |
| --- | --- | --- | --- | --- |
| unseen | 100.0% (512/512) | 100.0% (512/512) | 100.0% (231/231) | 100.0% (512/512) |
| train | 100.0% (512/512) | 100.0% (512/512) | 100.0% (246/246) | 100.0% (512/512) |

- 检查点 selfgen_vehicle_v4_joint1_devgrow_mi_freetopo_A_s0 第 325 步。首撞在 4.5–5.5 m 的有 234 条，低电未接触充电站 76 条，已接触但未充满 16 条，固定后缀双正确 59.0%，入行前首撞组横向偏差中位数 36.6 cm，教师为 3.4 cm。[诊断数据](selfgen_vehicle_v4_joint1_entry_diagnostics.json)
- 检查点 selfgen_vehicle_v4_joint1_devgrow_mi_freetopo_A_s0 第 520 步。首撞在 4.5–5.5 m 的有 211 条，低电未接触充电站 7 条，已接触但未充满 16 条，固定后缀双正确 63.7%，相反指令的平均差速响应 -0.001481，同状态教师为 0.3565，入行前首撞组横向偏差中位数 26.0 cm，教师为 3.4 cm。[诊断数据](selfgen_vehicle_v4_joint1_A_final_diagnostics.json)
- 检查点 selfgen_vehicle_v4_joint1_devgrow_mi_freetopo_B_s0 第 325 步。首撞在 4.5–5.5 m 的有 194 条，低电未接触充电站 112 条，已接触但未充满 30 条，固定后缀双正确 59.1%，相反指令的平均差速响应 0.01395，同状态教师为 0.3565，入行前首撞组横向偏差中位数 36.6 cm，教师为 3.4 cm。[诊断数据](selfgen_vehicle_v4_additional_pilots_diagnostics.json)
- 检查点 selfgen_vehicle_v4_joint1_mamba_stable_baseline_s0 第 260 步。首撞在 4.5–5.5 m 的有 299 条，低电未接触充电站 55 条，已接触但未充满 24 条。[诊断数据](selfgen_vehicle_v4_early_diagnostics.json)
- 检查点 selfgen_vehicle_v4_joint1_mamba_stable_baseline_s0 第 325 步。首撞在 4.5–5.5 m 的有 340 条，低电未接触充电站 21 条，已接触但未充满 30 条，固定后缀双正确 6.3%。[诊断数据](selfgen_vehicle_v4_joint1_mid_diagnostics.json)
- 检查点 selfgen_vehicle_v4_joint1_mamba_stable_baseline_s0 第 520 步。首撞在 4.5–5.5 m 的有 294 条，低电未接触充电站 1 条，已接触但未充满 14 条，固定后缀双正确 90.9%，相反指令的平均差速响应 0.0005699，同状态教师为 0.3565，入行前首撞组横向偏差中位数 30.8 cm，教师为 3.4 cm。[诊断数据](selfgen_vehicle_v4_joint1_effect_diagnostics.json)
- 检查点 selfgen_vehicle_v4_joint2_mamba_stable_baseline_s0 第 640 步。首撞在 4.5–5.5 m 的有 292 条，低电未接触充电站 11 条，已接触但未充满 61 条，固定后缀双正确 63.9%，相反指令的平均差速响应 5.268e-05，同状态教师为 0.3565，入行前首撞组横向偏差中位数 30.2 cm，教师为 3.4 cm。[诊断数据](selfgen_vehicle_v4_additional_pilots_diagnostics.json)
- 检查点 selfgen_vehicle_v4_joint3_mamba_stable_baseline_s0 第 560 步。首撞在 4.5–5.5 m 的有 115 条，低电未接触充电站 15 条，已接触但未充满 4 条，固定后缀双正确 92.3%，相反指令的平均差速响应 0.0003199，同状态教师为 0.3565，入行前首撞组横向偏差中位数 8.2 cm，教师为 3.4 cm。[诊断数据](selfgen_vehicle_v4_joint3_final_diagnostics.json)

## 双批留出门禁

每轮门禁使用两批各 512 条独立未见场景。Mamba Stable 与开发集选定的 DevGrow 各自必须在两批同时达到安全到达 ≥50%、行内无碰撞 ≥75%、低电充满 ≥90%、首停正确 ≥85%。

![双批留出安全到达](selfgen_vehicle_v4_gate.png)

| 配方 | 模型 | 场景种子 | 安全到达 | 行内无碰撞 | 低电充满 | 首停正确 | 通过 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| joint1 | Mamba Stable | 7310293 | 2.3% (12/512) | 5.7% (25/441) | 86.3% (201/233) | 45.7% (154/337) | 否 |
| joint1 | Mamba Stable | 7380611 | 3.3% (17/512) | 7.4% (31/420) | 90.0% (226/251) | 50.2% (162/323) | 否 |
| joint1 | DevGrow-MI-FreeTopo | 7310293 | 5.7% (29/512) | 15.8% (61/386) | 87.6% (204/233) | 53.6% (162/302) | 否 |
| joint1 | DevGrow-MI-FreeTopo | 7380611 | 3.9% (20/512) | 14.6% (55/378) | 83.3% (209/251) | 47.4% (127/268) | 否 |

- [joint1 原始门禁计数与校验值](selfgen_vehicle_v4_joint1_gate.json)

已完成的单模型筛查用于定位当前瓶颈，完整门禁还需选定的 DevGrow 检查点。

| 配方 | 模型 | 场景种子 | 安全到达 | 行内无碰撞 | 低电充满 | 首停正确 |
| --- | --- | --- | --- | --- | --- | --- |
| joint2 | Mamba Stable | 7441249 | 1.4% (7/512) | 8.8% (39/442) | 65.9% (168/255) | 51.4% (167/325) |
| joint2 | Mamba Stable | 7517693 | 1.6% (8/512) | 6.4% (28/435) | 69.9% (167/239) | 51.1% (168/329) |
| joint3 | Mamba Stable | 7613047 | 3.3% (17/512) | 20.3% (54/266) | 88.0% (221/251) | 52.7% (87/165) |
| joint3 | Mamba Stable | 7718749 | 4.7% (24/512) | 28.0% (76/271) | 84.6% (208/246) | 45.1% (82/182) |

第三轮第 560 次更新在开发集把 Mamba 的行内无碰撞提高到 30.4%，低电充满 89.8%，晚遮挡探针 100%。两批留出各有约半数车辆进入窄行，首停正确仍在 45.1%–52.7%。固定后缀重放的双正确率为 92.3%，平均指令对齐差速响应只有 0.000320，同状态教师为 0.3565。入口能否稳定穿行，以及记忆能否驱动足量出口转向，均未达到门槛。


## 正式配对结果

尚无完整正式评估，无法估计跨种子差异及反捷径效应。

## 因果审计与无回放适应

发育随机零模型、保度重排、损毁和开放路由适应的正式结果待门禁通过。

## ARM64 原生测速和数值核验

标记为 pilot 的记录是成熟掩码和权重导出的桌面预检。

| 模型 | 种子 / 更新 | 场景 | 步长 | p50 / p95 / p99 μs | FP32 最大误差 |
| --- | --- | --- | --- | --- | --- |
| DevGrow-MI-FreeTopo A | 0 / 520 | unseen | 160 | 17.30 / 19.40 / 51.90 | 5.96e-07 |
| DevGrow-MI-FreeTopo A | 0 / 520 | unseen | 256 | 17.40 / 29.00 / 67.10 | 5.96e-07 |
| DevGrow-MI-FreeTopo A | 0 / 520 | unseen | 384 | 17.60 / 30.30 / 63.10 | 5.96e-07 |
| DevGrow-MI-FreeTopo A | 0 / 520 | seen | 160 | 15.60 / 27.30 / 47.90 | 4.77e-07 |
| DevGrow-MI-FreeTopo A | 0 / 520 | seen | 256 | 16.00 / 23.70 / 38.70 | 4.77e-07 |
| DevGrow-MI-FreeTopo A | 0 / 520 | seen | 384 | 15.90 / 17.30 / 42.10 | 5.36e-07 |
| DevGrow-MI-FreeTopo B | 0 / 325 | unseen | 160 | 15.50 / 23.70 / 41.10 | 7.15e-07 |
| DevGrow-MI-FreeTopo B | 0 / 325 | unseen | 256 | 15.30 / 18.20 / 47.00 | 9.54e-07 |
| DevGrow-MI-FreeTopo B | 0 / 325 | unseen | 384 | 15.40 / 30.90 / 70.20 | 9.54e-07 |
| DevGrow-MI-FreeTopo B | 0 / 325 | seen | 160 | 15.90 / 18.00 / 39.90 | 9.54e-07 |
| DevGrow-MI-FreeTopo B | 0 / 325 | seen | 256 | 16.30 / 18.20 / 38.90 | 1.07e-06 |
| DevGrow-MI-FreeTopo B | 0 / 325 | seen | 384 | 16.00 / 21.80 / 43.40 | 1.07e-06 |

- A 峰值 105,322 MACs。[原生记录](selfgen_vehicle_v4_joint1_A_native_s0.json)
- B 峰值 84,086 MACs。[原生记录](selfgen_vehicle_v4_joint1_B_native_s0.json)

## 复现

- 主训练、留出门禁与正式评估由 `selfgen_vehicle_v4_study.py` 执行。
- 教师和策略轨迹诊断由 `selfgen_vehicle_v4_diagnose.py` 执行。
- 正式因果与无回放适应由 `selfgen_vehicle_v4_audit.py` 执行。
- 原生核验由 `selfgen_vehicle_v4_native.py` 调用现有 C++ 基准 ABI。
- [v4 单测日志](selfgen_vehicle_v4_tests.log)
- [v1–v4 联合回归日志](selfgen_vehicle_v4_regression.log)
- [静态 FreeTopo 与 Transformer 的 CUDA 热测](selfgen_vehicle_v4_graph_smoke.log)
- [门禁拦截正式训练的验证](selfgen_vehicle_v4_gate_barrier.log)
- [硬件与源文件指纹](selfgen_vehicle_v4_manifest.json)

- [批次与执行状态](selfgen_vehicle_v4_pipeline.json)
