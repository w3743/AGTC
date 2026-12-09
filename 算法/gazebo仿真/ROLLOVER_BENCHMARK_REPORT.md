# AGTC 复杂地形防翻车控制与零样本 Sim-to-Sim 基准评测报告

本报告汇总了 AGTC `30.0 kg` 履带底盘在 **N1X ARM64 主机（WSL2 `Ubuntu-26.04 aarch64`）** 上完成的统一仿真迁移、复杂地形防翻车安全强化学习训练、严格配对多基线对比、消融实验、Gazebo Jetty 零样本 Sim-to-Sim 闭环测试，以及 C++20 车端 CBF 护栏的差分一致性与合规核查结果。

---

## 1. 运行与迁移环境说明

- **目标计算平台（离线训练与仿真）**：NVIDIA RTX Spark N1X（ARM64，20 核 CPU，79.8 GiB 统一内存），WSL2 `Ubuntu-26.04 aarch64`
- **隔离 Python 训练环境**：`/opt/agtc-sim-venv`（`torch 2.14.1+cu130` CUDA 可用、`mujoco 3.17.0`、`scipy 1.18.1`、`matplotlib 3.11.2`）
- **Gazebo 零样本 Sim-to-Sim 容器**：`ghcr.io/openrobotics/gazebo:jetty-full`（`Gazebo Sim v10.5.0`，`linux/arm64`，`gz.transport` + DART 物理 `2 ms` 步长）
- **目录与边界台账**：完整迁移映射与受保护目录边界见 [MIGRATION_INVENTORY.md](MIGRATION_INVENTORY.md)

---

## 2. 核心架构：`FA-SafeRL-CBF` 与对称等变调速器

围绕复杂山地/农田横向横坡、陡坡脊线与低附着对开路面防翻车问题，本方案在统一仿真包 [rollover/](rollover/train.py) 与车端护栏 [onboard_cbf/](onboard_cbf/fa_cbf_filter.hpp) 中实现以下关键设计：

1. **精确结构孪生左右等变策略（Exact Structural Siamese Left-Right Equivariant Actor）**
   - 对观测 $s$ 及其左右镜像观测 $\mathcal{M}_s(s)$ 同时前向并对称合成：
     $$u_{\text{sym}}(s) = \frac{1}{2}\left(f_\theta(s) + \mathcal{M}_u\big(f_\theta(\mathcal{M}_s(s))\big)\right)$$
   - 在策略输出层结构化消除左/右地形偏置与零漂（校验误差：`v = 1.79e-07`, `w = 2.38e-07`）。
   - 采用中心化速度调幅残差（`governor_mode=2`）：$v_{\text{scale}} = 0.85 + 0.30 \tanh(u_0 + 0.35)$，$\Delta \omega = 0.40 \tanh(u_1)$，使策略既可降速避险又可在安全坡段适度提速。
2. **特权非对称双 Critic 安全强化学习（Privileged Asymmetric Dual-Critic PPO-Lagrangian）**
   - **Actor 观测（158 维）**：仅使用车端实测量（12 维 5 帧滑窗本体/IMU 历史 `60` 维 + `5` 维目标特征 + `9×9` 局部前视高程块 `81` 维等组合；无局部块消融版本自动屏蔽该前视通路）。
   - **Critic 特权观测（170 维）**：额外注入真值质量缩放、CoG 偏移、两侧地面摩擦系数、滑转率、实时力角安全裕度（$\theta_{\text{FA}}$）与执行器时延。
   - 独立分离 `Reward Critic` 与 `Safety Cost Critic`，配以 `Target-KL = 0.035` 早停与第 10 轮后冻结对称归一化统计量（RMS）。
3. **解析动态力角控制障碍函数（Dynamic Force-Angle CBF，Python / C++20 双端锁步）**
   - [stability.py](rollover/stability.py) 与零堆分配 C++20 头文件 [fa_cbf_filter.hpp](onboard_cbf/fa_cbf_filter.hpp) 严格保持公式级同步：
     - 纯干净 IMU 姿态与角速度/速度估算动态力角安全裕度 $\theta_{\text{FA}}$；
     - 结合高速向心惯性倾覆力矩约束（$|v_{\text{safe}}| > 1.35\text{ m/s}$ 启用严格向心力角上界）与临界侧倾恢复律（$|\phi| > 24^\circ$ 时按 $0.70 \cdot \text{dir}_{\text{down}} \cdot 1.8 + 0.30 \omega_{\text{safe}}$ 顺坡泄载并限制 $v \le 1.10\text{ m/s}$）。

---

## 3. MuJoCo 训练与严格配对基准测试（7 方法 × 3 种子）

所有 4 组 RL 方法均在 `18` 并行 MuJoCo 子进程中训练 `95` 轮（**`218,880` 交互步/种子**，覆盖 `0, 1, 2` 共 3 个独立随机种子，12 个完整训练产出于 [runs/rollover_sota_v1/](runs/rollover_sota_v1/eval_results.json)）。评测阶段使用逐回合固定物理随机种子配对协议（`Held-Out 120 局`、`OOD Extreme 60 局`）。

![训练动态曲线](runs/rollover_sota_v1/training_curves.png)

### 3.1 Held-Out（120 局严格配对测试，含 6 类复杂地形）

| 方法 | 种子数 | 翻车率 ↓ | 安全到达率 ↑ | 最小力角均值 $\min\theta_{\text{FA}}$ ($^\circ$) ↑ | P5 尾部 $\theta_{\text{FA}}$ ($^\circ$) ↑ | 最大侧倾均值 ($^\circ$) | 平均速度 (m/s) | CBF 干预率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PurePursuit` | 1 (确定性) | `17.5%` | `80.8%` | `6.0` | `-13.5` | `28.8` | `1.68` | `0.0%` |
| `TiltRule` | 1 (确定性) | **`9.2%`** | `71.7%` | `6.5` | `-12.6` | `27.7` | `1.17` | `0.0%` |
| `PurePursuit+FA-CBF` | 1 (确定性) | `14.2%` | `67.5%` | `6.4` | `-12.5` | `27.9` | `1.20` | `95.6%` |
| `asym_ppo` | 3 (`0,1,2`) | `15.3 ± 2.2%` | `81.1 ± 2.6%` | `7.0` | `-14.1` | `28.4` | `1.62` | `0.0%` |
| **`asym_ppo_lag`** | 3 (`0,1,2`) | `13.9 ± 1.6%` | **`83.6 ± 2.2%`** | **`7.3`** | `-12.7` | `28.1` | `1.65` | `0.0%` |
| `fa_saferl_cbf` | 3 (`0,1,2`) | `15.3 ± 0.8%` | `68.6 ± 1.0%` | `5.9` | `-12.9` | `28.4` | `1.19` | `81.5%` |
| `fa_saferl_cbf_nopatch` | 3 (`0,1,2`) | `12.2 ± 1.0%` | `70.8 ± 1.4%` | `6.3` | **`-12.5`** | `28.1` | `1.20` | `82.2%` |

### 3.2 OOD Extreme 极端泛化压力测试（60 局未见工况：`45 kg` 重载 / `+9 cm` 高重心 / 低附着系数）

| 方法 | 种子数 | 翻车率 ↓ | 安全到达率 ↑ | 最小力角均值 $\min\theta_{\text{FA}}$ ($^\circ$) ↑ | P5 尾部 $\theta_{\text{FA}}$ ($^\circ$) ↑ | 最大侧倾均值 ($^\circ$) | 平均速度 (m/s) | CBF 干预率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PurePursuit` | 1 | `66.7%` | **`30.0%`** | `-9.2` | `-19.1` | `42.4` | `1.31` | `0.0%` |
| `TiltRule` | 1 | `71.7%` | `10.0%` | `-8.7` | `-18.8` | `41.4` | `0.86` | `0.0%` |
| **`PurePursuit+FA-CBF`** | 1 | **`63.3%`** | `16.7%` | **`-7.2`** | `-17.9` | `39.5` | `0.89` | `96.3%` |
| `asym_ppo` | 3 | `70.6 ± 2.1%` | `25.0 ± 1.4%` | `-9.9` | `-19.2` | `43.7` | `1.26` | `0.0%` |
| `asym_ppo_lag` | 3 | `71.1 ± 4.2%` | `27.8 ± 4.8%` | `-9.0` | `-18.3` | `42.9` | `1.29` | `0.0%` |
| **`fa_saferl_cbf`** (RL 最优防翻) | 3 | **`63.9 ± 4.4%`** | `19.4 ± 2.8%` | `-8.4` | `-18.3` | `41.0` | `0.89` | `82.9%` |
| `fa_saferl_cbf_nopatch` | 3 | `65.6 ± 1.6%` | `20.6 ± 1.6%` | `-8.0` | **`-16.6`** | `40.8` | `0.91` | `80.7%` |

![帕累托前沿与分地形指标](runs/rollover_sota_v1/pareto_and_breakdown.png)

### 3.3 Held-Out 分地形家族明细（3 种子均值：翻车率 / 到达率 %）

| 地形家族 | `PurePursuit` | `TiltRule` | `PurePursuit+FA-CBF` | `asym_ppo` | `asym_ppo_lag` | `fa_saferl_cbf` | `fa_saferl_cbf_nopatch` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cross_slope`（横向边坡） | `50.0 / 50.0` | **`15.0` / `10.0`** | `30.0 / 5.0` | `48.3 / 48.3` | `40.0 / 56.7` | `38.3 / 5.0` | `28.3 / 3.3` |
| `steep_crest`（陡坡脊线） | `0.0 / 100.0` | `5.0 / 85.0` | `15.0 / 75.0` | **`0.0 / 100.0`** | **`0.0 / 100.0`** | `10.0 / 80.0` | `3.3 / 88.3` |
| `asymmetric_moguls`（交叉起伏丘） | `10.0 / 85.0` | `5.0 / 90.0` | `5.0 / 90.0` | `5.0 / 95.0` | `5.0 / 93.3` | **`3.3 / 96.7`** | **`3.3 / 96.7`** |
| `boulder_steps`（碎石台阶） | `10.0 / 90.0` | **`0.0 / 100.0`** | `10.0 / 85.0` | `13.3 / 83.3` | `16.7 / 83.3` | `13.3 / 85.0` | `16.7 / 83.3` |
| `diagonal_ridge`（对角斜脊） | `0.0 / 100.0` | `0.0 / 100.0` | `0.0 / 100.0` | `0.0 / 100.0` | `0.0 / 100.0` | `0.0 / 100.0` | `0.0 / 100.0` |
| `split_mu_slip`（低附着对开滑坡） | `35.0 / 60.0` | `30.0 / 45.0` | `25.0 / 50.0` | `25.0 / 60.0` | **`21.7 / 68.3`** | `26.7 / 45.0` | `21.7 / 53.3` |

### 3.4 配对自助法（Paired Bootstrap, `seed_0` 95% CI）与客观权衡分析

来自 [eval_results.json](runs/rollover_sota_v1/eval_results.json) 的 `paired_ci`（`fa_saferl_cbf` vs 各基线）：
- **Held-Out 120 局**：`fa_saferl_cbf` vs `PurePursuit` 翻车差 `-1.7%` `[-10.0%, +6.7%]`、到达差 `-13.3%` `[-22.5%, -4.2%]`；vs `asym_ppo` 翻车差 `+1.7%` `[-5.0%, +9.2%]`、到达差 `-15.0%` `[-22.5%, -8.3%]`。
- **OOD 60 局**：`fa_saferl_cbf` vs `asym_ppo` 翻车差 `-3.3%` `[-15.0%, +8.3%]`；vs `PurePursuit` 翻车差 `+3.3%` `[-10.0%, +15.0%]`。

**如实权衡分析（诚实报告优势与不足）**：
1. **分布内综合性能最强为 `asym_ppo_lag`**：在 Held-Out 120 局中，`asym_ppo_lag` 取得了全方法最高的**安全到达率 `83.6 ± 2.2%`** 与最高的**力角安全裕度 `7.3°`**，平均巡航速度保持在 `1.65 m/s`，且相比 `PurePursuit` 降低了 `3.6 pp` 翻车率（`17.5% -> 13.9%`），证明特权安全 Critic + Lagrangian 对偶约束有效提升了坡道与低附着滑坡通过率（`split_mu_slip` 到达率 `60.0% -> 68.3%`）。
2. **分布外极端过载防翻最优为解析 CBF 保护组**：当车辆承受 `+50%` 极限配重（`45 kg`、`+9 cm` CoG）与低摩擦 OOD 冲击时，纯神经策略（`asym_ppo` `70.6%`、`asym_ppo_lag` `71.1%`）与经验规则（`TiltRule` `71.7%`）翻车率急剧上升，而解析力角 CBF 护栏（`PurePursuit+FA-CBF` `63.3%`、`fa_saferl_cbf` `63.9 ± 4.4%`）保持了最低的翻车率与最高尾部力角下界。
3. **保守护栏的代价**：当前解析 `FA-CBF` 在 Held-Out 中的平均干预率达 `81.5%–95.6%`，导致均值速度由 `1.65 m/s` 降至 `1.19–1.20 m/s`，并在 `cross_slope` 上因顺坡泄载转向频繁使到达率下降至 `5.0%`（未在 32 s 内完赛超时，而非翻车）。因此，`fa_saferl_cbf_nopatch` 在 Held-Out 上的表现（翻车 `12.2%` / 到达 `70.8%`）略好于带高程块版本，表明 CBF 高频介入下，过于激进的局地高程响应反而略增横向干扰。**建议部署策略：常规作业由 `asym_ppo_lag` 输出主控指令，极端/未知重栽场景叠加 `FA-CBF` 硬件级兜底并调优横坡顺坡退出阈值。**

---

## 4. Gazebo Jetty 零样本 Sim-to-Sim 闭环评测

在 `ghcr.io/openrobotics/gazebo:jetty-full`（DART 物理引擎、`2 ms` 步长、`DiffDrive` 16 滚轮全驱动、`Imu` + `OdometryPublisher`）中直接加载各方法 `seed_0/best_actor.npz`（零微调）闭环测试。评测脚本 [gazebo_eval.py](rollover/gazebo_eval.py) 在运行时自动构造仅剥离 `gz-sim-sensors-system` 相机渲染插件的 `/tmp/agtc_headless_*.sdf` 临时副本以确保 DART 物理全速步进，仓库内的 GUI 世界文件仍完整保留双目相机配置。完整原始输出见 [gazebo_sim2sim_results.json](runs/rollover_sota_v1/gazebo_sim2sim_results.json)。

### 4.1 `agtc_rollover_gauntlet`（五区复杂地形，30 s 仿真时长）

| 方法 | 路点进度 | 翻车 | 最小力角 $\min\theta_{\text{FA}}$ ($^\circ$) ↑ | 最大侧倾 ($^\circ$) | 最大俯仰 ($^\circ$) | 平均速度 (m/s) | CBF 干预率 | 终点坐标 `[x, y, z]` |
|---|---:|:---:|---:|---:|---:|---:|---:|---|
| `PurePursuit` | `2 / 8` | 否 | `30.76` | `14.30` | `22.14` | `0.354` | `0.0%` | `[10.49, -0.19, 1.06]` |
| `TiltRule` | `3 / 8` | 否 | `23.91` | `18.47` | `26.01` | `0.359` | `0.0%` | `[10.67, -0.09, 1.15]` |
| `PurePursuit+FA-CBF` | `2 / 8` | 否 | `21.12` | `23.25` | `21.99` | `0.352` | `98.4%` | `[10.49, -0.05, 1.06]` |
| `asym_ppo` | `3 / 8` | **是** (`t=14.7s`) | `-8.53` | `47.41` | `39.78` | `0.885` | `0.0%` | `[11.25, -1.92, 0.90]` |
| `asym_ppo_lag` | `2 / 8` | 否 | `23.05` | `22.02` | `22.40` | `0.353` | `0.0%` | `[10.49, 0.19, 1.06]` |
| **`fa_saferl_cbf`** | **`3 / 8`** | 否 | **`26.10`** | **`16.10`** | `26.02` | `0.365` | `89.6%` | `[10.76, 0.15, 1.19]` |
| `fa_saferl_cbf_nopatch` | `2 / 8` | 否 | `21.64` | `20.16` | `22.48` | `0.352` | `90.8%` | `[10.49, -0.52, 1.06]` |

### 4.2 `agtc_rubicon`（OpenRobotics Fuel Rubicon 实景越野地形，20 s 仿真时长）

| 方法 | 路点进度 | 翻车 | 最小力角 $\min\theta_{\text{FA}}$ ($^\circ$) ↑ | 最大侧倾 ($^\circ$) | 最大俯仰 ($^\circ$) | 平均速度 (m/s) | CBF 干预率 | 终点坐标 `[x, y, z]` |
|---|---:|:---:|---:|---:|---:|---:|---:|---|
| `PurePursuit` | `3 / 4` | 否 | `30.37` | `13.22` | `9.84` | `0.736` | `0.0%` | `[5.68, 11.55, 2.24]` |
| `TiltRule` | `2 / 4` | 否 | `28.55` | `14.52` | `13.49` | `0.945` | `0.0%` | `[9.43, 9.27, 1.98]` |
| `PurePursuit+FA-CBF` | `2 / 4` | 否 | `30.03` | `13.59` | `15.68` | `0.905` | `23.6%` | `[10.05, 7.42, 1.83]` |
| `asym_ppo` | `3 / 4` | 否 | `31.16` | `12.32` | `10.56` | `0.736` | `0.0%` | `[6.05, 11.49, 2.23]` |
| `asym_ppo_lag` | `3 / 4` | 否 | `31.36` | `12.94` | `11.18` | `0.638` | `0.0%` | `[6.93, 11.43, 2.07]` |
| **`fa_saferl_cbf`** | **`3 / 4`** | 否 | **`31.93`** | `13.06` | `10.90` | `0.636` | `22.4%` | `[6.98, 11.44, 2.05]` |
| `fa_saferl_cbf_nopatch` | `2 / 4` | 否 | `28.92` | `13.76` | `19.58` | `0.944` | `9.0%` | `[9.46, 6.31, 1.72]` |

> **Sim-to-Sim 关键结论**：在 Gazebo DART 跨引擎零样本测试中，无约束的 `asym_ppo` 在爬越 Zone 2（`21.8°` 陡坡顶脊）时高速冲出坡侧发生真翻车（`minFA = -8.53°`, `roll = 47.41°`）；而 `asym_ppo_lag` 与 `fa_saferl_cbf` 在两个跨引擎世界中均 `0` 翻车，其中 `fa_saferl_cbf` 在 Gauntlet（`minFA = 26.10°`, 3/8 路点）与 Rubicon（`minFA = 31.93°`, 3/4 路点）上均取得了所有强化学习方法中的最高动态力角安全裕度。

---

## 5. C++20 车端 CBF 差分一致性与 `AGENTS.md` 合规台账

按照仓库 [AGENTS.md](../../AGENTS.md) 车载软件语言与性能硬约束，车端实时防翻车安全滤波器严格使用零堆分配 C++20 实现（[fa_cbf_filter.hpp](onboard_cbf/fa_cbf_filter.hpp)），并通过主机差分测试脚本 [run_parity.py](onboard_cbf/run_parity.py) 验证与 Python 研究参考模型的严格数值等价（结果见 [cpp_parity_results.json](runs/rollover_sota_v1/cpp_parity_results.json)）：

| 验证项目 | 实测值 | 状态 |
|---|---|---|
| 随机边缘状态采样数（`seed=20261208`） | `10,000` | 通过 |
| `-ffast-math` 编译期拦截（`#error`） | `true`（拒绝编译并退出非零） | 通过 |
| C++20 `-O3 -std=c++20 -Wall -Wextra -Werror` `theta_fa_deg` 最大绝对误差 | `1.421e-14 deg` | 通过 |
| `v_safe` 最大绝对误差 | `4.441e-16 m/s` | 通过 |
| `omega_safe` 最大绝对误差 | `4.441e-16 rad/s` | 通过 |
| `intervened` 拦截标志不一致次数 | `0 / 10000` | 通过 |
| NaN / Inf 故障安全保护检查 | `true` | 通过 |

### 目标板端（RK3588）性能与部署证据状态（遵守 [AGENTS.md](../../AGENTS.md) 第 4–6 条）

> [!IMPORTANT]
> 本次工作仅访问 N1X ARM64 开发机，未连接实车或 RK3588 目标板。**绝不以 N1X 主机测试替代 RK3588 板端实测。**

| 交付维度 | 当前证据 / 声明值 |
|---|---|
| 车端部署模块与语言 | `onboard_cbf/fa_cbf_filter.hpp`（纯 C++20 零堆分配，无 Python 运行时依赖；已迁移替代策略侧胶水） |
| 离线训练/仿真/评估工具（不上车） | Python + MuJoCo + PyTorch + Gazebo Jetty Docker（仅开发机/工作站运行） |
| RK3588 单步控制周期 / P99 / WCET | **TBD（板端待实测）** |
| RK3588 CPU / 内存占用 / 功耗 / 温度降频门禁 | **TBD（板端待实测）** |
| 车端整机验收结论 | **未完成（待实车/RK3588 挂载闭环标定与压力实测后签收）** |

---

## 6. 一键复现与可视化启动命令

### 6.1 启动 Gazebo Jetty 图形界面（Windows PowerShell）

```powershell
# 启动 AGTC 复杂防翻车考验场（默认 GPU D3D12 加速）
wsl -d Ubuntu-26.04 -- /mnt/c/pinoeer/AGTC/算法/gazebo仿真/scripts/run_gazebo.sh gauntlet

# 启动 AGTC + OpenRobotics Rubicon 越野地形
wsl -d Ubuntu-26.04 -- /mnt/c/pinoeer/AGTC/算法/gazebo仿真/scripts/run_gazebo.sh agtc_rubicon

# 如需软件光栅化稳定模式，附加 --sw
wsl -d Ubuntu-26.04 -- /mnt/c/pinoeer/AGTC/算法/gazebo仿真/scripts/run_gazebo.sh --sw gauntlet
```

### 6.2 复现 MuJoCo 评估、C++20 差分测试、绘图与 Gazebo Sim-to-Sim（WSL2）

```bash
# 1. C++20 车端 CBF 差分一致性校验（10,000 样本 + -ffast-math 拒绝检查）
/opt/agtc-sim-venv/bin/python /mnt/c/pinoeer/AGTC/算法/gazebo仿真/onboard_cbf/run_parity.py

# 2. 重新运行 MuJoCo 120 局 Held-Out + 60 局 OOD 严格配对评测
/opt/agtc-sim-venv/bin/python /mnt/c/pinoeer/AGTC/算法/gazebo仿真/rollover/eval_suite.py \
  --runs-root /mnt/c/pinoeer/AGTC/算法/gazebo仿真/runs/rollover_sota_v1

# 3. 重新生成论文级训练曲线与帕累托图表
/opt/agtc-sim-venv/bin/python /mnt/c/pinoeer/AGTC/算法/gazebo仿真/rollover/plot_results.py \
  --runs-root /mnt/c/pinoeer/AGTC/算法/gazebo仿真/runs/rollover_sota_v1

# 4. 运行 Gazebo Jetty 零样本 Sim-to-Sim 闭环基准（Docker 内）
docker run --rm -v /root/.gz:/root/.gz -v /mnt/c/pinoeer/AGTC:/workspace \
  -e "GZ_SIM_RESOURCE_PATH=/workspace/算法/gazebo仿真/models:/workspace/算法/gazebo仿真/worlds:/root/.gz/fuel" \
  ghcr.io/openrobotics/gazebo:jetty-full \
  python3 /workspace/算法/gazebo仿真/rollover/gazebo_eval.py \
  --runs-root /workspace/算法/gazebo仿真/runs/rollover_sota_v1 \
  --rubicon-hfield /workspace/算法/gazebo仿真/runs/rollover_sota_v1/rubicon_hfield.npy
```
