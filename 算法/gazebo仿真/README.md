# AGTC 统一仿真与复杂环境防翻车框架（Gazebo Jetty + MuJoCo）

本目录是 AGTC 30 kg 履带底盘的**统一仿真、复杂地形防翻车训练（`FA-SafeRL-CBF`）与零样本 Sim-to-Sim 验收入口**。关于与其他历史仿真目录的关系，见 [迁移与整理台账](MIGRATION_INVENTORY.md)。

## 目录结构

- `models/`：统一 30 kg 履带代理模型（[Gazebo SDF 1.11](models/agtc_rover/model.sdf)、[MuJoCo MJCF](models/agtc_rover_mujoco.xml)）
- `worlds/`：Gazebo Jetty 复杂防翻车考验场（[agtc_rollover_gauntlet.sdf](worlds/agtc_rollover_gauntlet.sdf)）与 Fuel 实景越野场（[agtc_rubicon.sdf](worlds/agtc_rubicon.sdf)）
- `scripts/`：WSL2 `aarch64` Docker 一键启动脚本 [run_gazebo.sh](scripts/run_gazebo.sh)
- `rollover/`：`FA-SafeRL-CBF` 核心代码（动态力角稳定裕度 + 解析 CBF 护栏、6 类复杂地形生成器、16 并行 MuJoCo 环境、非对称 PPO-Lagrangian 训练、多种子评估与 Gazebo 零样本 Sim-to-Sim 闭环）
- `onboard_cbf/`：符合 [AGENTS.md](../../AGENTS.md) 车端约束的零堆分配 C++20 力角 CBF 护栏与主机差分测试（RK3588 板端性能标为 **TBD**）

## 一键打开 Gazebo 图形界面（Windows PowerShell）

```powershell
# 1. 打开 AGTC 五区复杂防翻车考验场（默认启用 N1X GPU D3D12 加速）
wsl -d Ubuntu-26.04 -- /mnt/c/pinoeer/AGTC/算法/gazebo仿真/scripts/run_gazebo.sh gauntlet

# 2. 打开 AGTC + Rubicon 越野地形（预缓存 Fuel 世界）
wsl -d Ubuntu-26.04 -- /mnt/c/pinoeer/AGTC/算法/gazebo仿真/scripts/run_gazebo.sh agtc_rubicon

# 如需纯软件稳定渲染，加 --sw
wsl -d Ubuntu-26.04 -- /mnt/c/pinoeer/AGTC/算法/gazebo仿真/scripts/run_gazebo.sh --sw gauntlet
```

> 说明：Windows 下仓库挂载在 WSL2 的 `/mnt/c/pinoeer/AGTC`，容器内映射到 `/workspace`；WSL2 侧也保留了 `/root/agtc-gazebo/run_gazebo.sh` 快捷转发脚本。

## 防翻车训练与基准评测摘要（2026-12-08）

已完成 **N1X ARM64 (`Ubuntu-26.04`)** 上 4 种强化学习算法 × 3 种子（`218,880` 步/种子）的 18 并行 MuJoCo 训练、严格配对 Held-Out (120 局) / OOD (60 局) 基准评测、Gazebo Jetty 零样本 Sim-to-Sim 闭环测试与 C++20 车端 CBF 差分对拍：

- **MuJoCo Held-Out (120 局)**：`asym_ppo_lag` 取得最高安全到达率 **`83.6 ± 2.2%`** 与最高力角裕度 **`7.3°`**（速度 `1.65 m/s`，翻车率 `13.9 ± 1.6%` vs `PurePursuit` `17.5%`）；保守启发式 `TiltRule` 翻车率 `9.2%` 但速度仅 `1.17 m/s`、到达率降至 `71.7%`。
- **MuJoCo OOD Extreme (60 局，`45 kg` / `+9 cm CoG` / 低附着)**：解析 CBF 护栏显著压低翻车风险（`PurePursuit+FA-CBF` `63.3%`、`fa_saferl_cbf` `63.9 ± 4.4%` vs 无约束 `asym_ppo_lag` `71.1%` / `TiltRule` `71.7%`）。
- **Gazebo Jetty 零样本 Sim-to-Sim**：在五区防翻车考验场中，无约束 `asym_ppo` 在陡坡脊线翻车（`minFA = -8.53°`, `roll = 47.41°`）；`fa_saferl_cbf` 与 `asym_ppo_lag` 在 Gauntlet 及 Fuel Rubicon 实景地形中均 **`0` 翻车**，且 `fa_saferl_cbf` 取得最高 RL 力角裕度（`26.10°` / `31.93°`）。
- **C++20 车端护栏校验**：`onboard_cbf/fa_cbf_filter.hpp` 与 Python 10,000 次差分最大误差 `1.42e-14 deg`（`0` 拦截差异），拒绝 `-ffast-math`；RK3588 板端 WCET/功耗/热状态严格标注为 **TBD（板端待实测）**。

完整数据、消融、配对置信区间与可复现图表见 [ROLLOVER_BENCHMARK_REPORT.md](ROLLOVER_BENCHMARK_REPORT.md) 、[训练曲线](runs/rollover_sota_v1/training_curves.png) 与 [帕累托分析图](runs/rollover_sota_v1/pareto_and_breakdown.png)。
