# FreeTopo-RNN & Micro-AGTC 技术规格说明书

本规格书定义 `算法/脑区网络研究/` 下的全新原型实现，目标是在**无物理距离限制**的前提下，通过**稀疏按需唤醒 + 异质时间常数 + 低秩窄带白质通信 + 多维具身内驱环境**，让循环神经网络自发分化出功能专精、可通过双分离损毁实验验证的“动物式脑区结构”，并兑现单线程 CPU 真实计算提速。

## Standardized Technical Nomenclature

主架构称为 **FreeTopo-RNN**。兼容类名为 `FreeTopoCAN`，公开别名为 `FreeTopoRNN = FreeTopoCAN`。原有四项扩展均关闭时称为 **FreeTopo-RNN-Base**，全部开启时称为 **FreeTopo-RNN-Full**。Adaptive-K 与全局 FiLM 独立启用，默认关闭。

- **Top-K Modular State Freezing**（RIMs / Sparse MoE）
- **Learnable Leaky Integration**（`tau_m` / `alpha_m`）
- **Low-Rank Sparse Graph Message Passing + QK Edge Gating**（`A`, `U`, `V`, `W_q`, `W_k`）
- **Block-Diagonal Fast Weights / Gated Delta Rule**（Block-FWP，Schmidhuber 1992，Schlag et al. 2021，Yang et al. 2024）
- **Learnable Input EMA**（Ma et al. 2023）
- **Prediction-Error Feedback / ICM**（Rao & Ballard 1999，Pathak et al. 2017）
- **Signed Graph Message Passing**（Signed-Graph）
- **Double-Dissociation Lesion Analysis & Counterfactual Routing Intervention**（CFR-Audit 为后者的报告名称）

## 0. 目录与边界约束

- **工作目录**：所有代码、测试与运行产出严格放在 `c:\pinoeer\AGTC\算法\脑区网络研究\`。
- **严禁改动**：不得修改 `算法/rnn研究/` 与 `算法/仿真训练环境/` 下任何文件。
- **Python 解释器**：`c:\pinoeer\AGTC\算法\rnn研究\.venv\Scripts\python.exe`（Python 3.12.14 + PyTorch 2.14.1+cpu + NumPy 2.5.4 + matplotlib）。
- **无虚假结果**：所有训练曲线、单线程 CPU 延迟、损毁实验与适应指标必须来自真实执行结果，不得伪造或跳过失败项。

---

## 1. `micro_agtc.py` — 极速向量化 2D 具身多内驱小世界

必须使用纯 PyTorch 实现全批量向量化 `[B, ...]` 仿真，**严禁在 batch 维度 `B` 上写 Python `for` 循环**。

### 1.1 物理与运动学
- **场地**：正方形连续平面 `[-5.0, 5.0]^2` 米，控制步长 `dt = 0.1` 秒。
- **默认步数**：训练 `T_train = 96` 步（9.6 秒）；评估 `T_eval = 160` 步（16.0 秒）。
- **车体状态**：`x, y, theta, v_L, v_R, psi, battery`（均以可微张量维护）：
  - 动作输入 `action = [u_L, u_R, u_gimbal] in [-1, 1]^3`。
  - 履带一阶惯性：`v_max = 2.0 m/s`，`tau_track = 0.25 s`，`v_L_next = v_L + (dt / tau_track) * (u_L * v_max - v_L)`（右轮同理）。
  - 地形摩擦/打滑与单侧阻力：`mu ~ Uniform(0.45, 1.0)`（每回合随机采样）；`left_drag` 默认 `1.0`（持续适应测试时可设为 `0.55` 模拟左履带机械阻力突增）。
  - 实际牵引：`v_L_eff = v_L * mu * left_drag`，`v_R_eff = v_R * mu`；`v_fwd = 0.5 * (v_L_eff + v_R_eff)`，`omega = (v_R_eff - v_L_eff) / W_track`（`W_track = 0.45 m`）。
  - 车体中心：`x += v_fwd * cos(theta) * dt`，`y += v_fwd * sin(theta) * dt`，`theta = wrap_pi(theta + omega * dt)`；当 `battery` 耗尽时，电机驱动效率软衰减：`drive_scale = sigmoid((battery - 0.04) / 0.025)`，直接作用于 `v_fwd, omega`（电量耗尽物理停摆）。
  - 云台相对偏航角：`psi = wrap_pi(psi + u_gimbal * 2.8 * dt)`（连续角度维护，观测输出 `cos(psi), sin(psi)` 避免跳变）。

### 1.2 场景对象与部分可观测 + 遮挡窗口
每回合向量化生成：
- **障碍物**：`N_obs = 6` 个圆形障碍物，半径 `r_obs ~ Uniform(0.35, 0.60)` 米，随机分布但与出生点 `(x0, y0)`、目标 `A/B`、充电站 `Charger` 保持安全间隔。
- **两个目标与一个充电站**：`target_A`、`target_B`、`charger`（坐标在 `[-4.2, 4.2]^2`，距出生点 `1.8 ~ 5.5 m`，且互相间隔 `>= 1.8 m`）。
- **任务规则**：`rule_A in {0, 1}`、`rule_B = 1 - rule_A`。规则 `A` 激活时须抵达并停靠 `target_A`；规则 `B` 激活时须抵达 `target_B`。
- **可微遮挡窗口（强制工作记忆）**：每回合随机采样遮挡开始步 `t_occ_start ~ [24, 36]`（评估按比例或 `[32, 48]`），遮挡时长 `occ_len ~ [32, 44]`（评估 `[40, 56]`）。在 `[t_occ_start, t_occ_start + occ_len)` 期间，`target_A` 与 `target_B` 在云台相机中完全不可见（信号乘 `0.0`），但充电站和障碍物仍可被视野观测到。这样自然拆出四个必须协同的能力：防碰撞、云台主动搜索、遮挡期长时工作记忆、低电自主寻站充电。

### 1.3 四模态异构观测（总计 50 维，同时支持 dict 与扁平拼接）
1. `gimbal_cam`（`[B, 32]` = `8 rays × 4 channels`）：
   - 以 `theta + psi` 为中心在 `[-30°, +30°]` 均匀分布 8 条射线，探测距离 `R_cam = 6.0 m`。
   - 4 个通道分别为 `(obstacle_prox, targetA_sig, targetB_sig, charger_sig)`。
   - 必须使用**平滑可微角核与距离衰减**：`w_ang = exp(-0.5 * (d_ang / 0.18)^2) * sigmoid((0.56 - |d_ang_to_center|) / 0.08)`，距离项 `prox = sigmoid((R_cam - dist) / 0.35) * clamp(1.0 - dist / R_cam, 0.0, 1.0)`。确保云台旋转存在平滑可微梯度，同时视野外物体真正衰减到接近 0。
2. `lidar`（`[B, 8]`）：
   - 周向 360° 均匀分布 8 条射线，探测半径 `R_lidar = 2.2 m`，仅感知障碍物与场地边界墙体（近距防撞快速反射通道）。
3. `proprio`（`[B, 6]`）：
   - `(v_L / v_max, v_R / v_max, cos(psi), sin(psi), omega / 4.0, mu)`（本体速度、云台角、车体角速度与附着估计）。
4. `context`（`[B, 4]`）：
   - `(battery, rule_A, rule_B, any_target_visible)`，其中 `any_target_visible = clamp(max(targetA_sig, targetB_sig), 0, 1)`。

### 1.4 物理电量与内驱损失（零手写策略规则）
- **电量演化**：每回合初始 `battery ~ Uniform(0.35, 0.95)`（并在低电能力测试时专门测 `Uniform(0.28, 0.42)`）。
  - 消耗：`drain = dt * (0.012 + 0.028 * 0.5 * (|u_L| + |u_R|) + 0.008 * active_compute_frac)`。
  - 充电：当距 `charger` 距离小于 `0.75 m` 时平滑回充 `charge = dt * 0.28 * sigmoid((0.70 - dist_charger) / 0.12)`，`battery = clamp(battery + charge - drain, 0.0, 1.0)`。
- **可微多内驱训练损失**（严格不写“云台往哪转”或“几步去充电”的人工状态机，只给结果内驱 + 下一帧自监督世界模型）：
  1. `goal_loss`：活跃目标距离归一值 `dist_goal / 5.0` 的轨迹加权平均（末段权重更高）+ 平滑靠近奖励 `-exp(-dist_goal^2 / (2 * 0.55^2))`。
  2. `collision_loss`：与障碍物侵入惩罚 `relu(r_obs + r_rover - dist + 0.05)^2`（`r_rover = 0.25 m`）+ 越界惩罚 `relu(|x| - 4.7)^2 + relu(|y| - 4.7)^2`。
  3. `battery_loss`：低电量生存惩罚 `relu(0.18 - battery)^2`（加上电池耗尽物理停摆本身就会惩罚 `goal_loss`）。
  4. `action_reg`：极轻度动作能耗平滑正则 `1e-3 * mean(action^2)`。
  5. `world_model_loss`：MSE 预测下一步可观测量 `target_next = cat([next_lidar, next_proprio, next_battery, next_any_target_visible])`（共 16 维）。
- **硬评估指标（Evaluation Metrics，用于报告和损毁实验）**：
  - `reached_goal`：最终或末段 10 步内距活跃目标 `< 0.55 m`；
  - `occluded_reach_rate`：在发生遮挡的回合中成功抵达活跃目标的比例；
  - `avoided_collision`：整回合未发生 `dist < r_obs + r_rover` 且未越界的比例；
  - `survived_battery`：整回合始终保持 `battery > 0.05` 的比例；
  - `low_bat_charge_rate`：在初始低电（`battery_0 < 0.45`）回合中成功驶入充电站并回充的比例；
  - `target_scanned_ratio`：回合内云台至少扫描锁定活跃目标（`sig > 0.25`）的回合比例。

---

## 2. `freetopo_can.py` — FreeTopo-RNN 模型规范

### 2.1 核心超参数（默认值）
- `M = 16` 个自由微柱（Assembly）
- `d = 48` 每个微柱宽度（全脑总神经元 `768`）
- `K = 5` 每步硬唤醒预算（可配置 `K in [4, 6]`；其余 `M - K` 个微柱休眠并精确冻存状态）
- `r = 8` 跨微柱白质通信低秩瓶颈维度
- `mod_dim = 16` 4 路感觉模态各自编码后的特征维度

### 2.2 关键组件与数学流
1. **4 路模态编码器（与基准模型共享相同结构的轻量 Linear+ReLU 编码器）**：
   - `gimbal_cam (32 -> 16)`, `lidar (8 -> 16)`, `proprio (6 -> 16)`, `context (4 -> 16)`，拼接为 `z [B, 4, 16]`。
2. **自由竞争的感觉入口（不预设功能区标签）**：
   - 学习模态-微柱亲和矩阵 `E = sigmoid(E_logits)` `[4, M]`（附带 `L1` 稀疏惩罚，促使其自动分化某些微柱专吃视觉、某些专吃雷达、某些专吃上下文）。
   - 每个微柱 `m` 的感觉输入投影为 `P_m(z)`：可参数化为 `[4, M, mod_dim, d]`，得到 `x_in[b, m, d] = sum_a E[a, m] * (z[b, a] @ P[a, m])`。
3. **丘脑/基底节路由中枢（按需唤醒）**：
   - 输入：`cat([z.flatten(1), m_prev.flatten(1)], dim=-1)`（维度 `64 + M*r = 192`），经小型两层 MLP (`192 -> 64 -> M`) 输出唤醒打分 `s_t [B, M]`。
   - **Straight-Through Top-K**：`topk_idx = topk(s_t, k=K, dim=-1).indices`，生成精确二值硬掩码 `u_hard [B, M]`（每样本恰有 `K` 个 1）。
   - 固定 K 路由使用 `softmax(s_t)`，训练以 `min(K * p_t, 1)` 作直通梯度。损毁在选择后清零目标模块的门控、状态及快权重，空缺保留。
   - **Dynamic Adaptive-K**（默认关闭）：可学习阈值 `θ` 初始化为 0。先取前 `k_max` 个候选，保留前 `k_min` 个及分数严格高于 `θ + Δθ` 的候选。确定性掩码使用原分数，训练执行掩码使用加噪分数，直通梯度使用 `sigmoid(s_t − θ − Δθ)`。预算正则为 `0.15 * (mean(sum(p_t)) - k_target)^2`。默认边界与目标为 `2, 8, 4.0`，启用时须满足 `1 ≤ k_min ≤ k_target ≤ k_max ≤ M`。CFR-Audit 仍可强制指定固定路由。
   - **防死区负载均衡正则（Anti-Dead-Assembly Loss）**：不强制完全均匀（否则会毁掉稀疏专业化），仅惩罚长时间几乎从不唤醒的彻底死区：例如 `usage = mean_batch_time(p_t)`，仅惩罚 `relu(0.08 - usage)^2` 与极端垄断 `relu(usage - 0.75)^2`。
4. **无距离限制的双时间尺度白质连接 + 低秩动态路由**：
   - 慢结构白质矩阵：`A = sigmoid(A_logits) * (1 - I_M)` `[M, M]`（任意两微柱均可 1 跳直连，无距离惩罚，带 `L1(A)` 稀疏正则）。
   - 快动态路由：`q_i(t) = W_q[i] @ h_prev[i]` (`[B, M, r]`)，`k_j = W_k[j] @ m_prev[j]` (`[B, M, r]`)，`g_ij(t) = sigmoid((q_i @ k_j^T) / sqrt(r))`。
   - 跨区消息：`c_i(t) = U[i] @ (sum_{j != i} A[i, j] * g_ij(t) * m_prev[j])`，其中 `U` 形状 `[M, r, d]`。
   - **关键细节**：`c_i(t)` 仅依赖 `h_prev` 和 `m_prev`，与当前步 `x_in[i]` 的更新解耦，这使得 `step_sparse_cpu` 只需对 `u_hard == 1` 的 `K` 个微柱计算 `x_in[i], q_i, c_i`！
5. **局部微柱门控单元 + 可学习异质时间常数 `tau_m`**：
   - 私有时间常数：`tau_logits` 对数均匀初始化覆盖 `tau in [1.2, 80.0]` 步（即 `alpha_m = clamp(sigmoid(tau_logits), 0.01, 0.95)` 覆盖快反射到长保持）。
   - 局部融合：拼合 `[x_in[i], c_i, h_prev[i]]`（`3*d`），通过分块线性 `W_cell [M, 3*d, 2*d]` + `b_cell [M, 2*d]` 得到 `z_gate, cand_pre`：
     - `g_loc = sigmoid(z_gate)`，`cand = tanh(cand_pre)`
     - `h_cand = h_prev + alpha_m * g_loc * (cand - h_prev)`
   - **休眠冻存更新**：
     - `h_new = h_prev + u_t.unsqueeze(-1) * (h_cand - h_prev)`
     - 仅唤醒微柱更新外发消息：`m_cand = einsum('bmd,mdr->bmr', h_new, V)`，`m_new = m_prev + u_t.unsqueeze(-1) * (m_cand - m_prev)`
     - 若存在 `lesion_mask`：对被损毁微柱强制置零 `h_new`, `m_new`。
6. **稀疏读出与头**：
   - 读出亲和度：`R = sigmoid(R_logits)` `[M]`（带 `L1(R)` 稀疏正则）。
   - `feat = (R.view(1, M, 1) * h_new).reshape(B, M * d)`。
   - 策略头：`mean = tanh(action_head(feat))`（训练时支持 reparameterized Gaussian 采样 `tanh(atanh_safe(mean) + exp(log_std) * eps)` 或直接 `clamp(mean + exp(log_std) * eps, -1, 1)`，使用光滑截断或 `tanh(pre_action + std * eps)` 保证梯度干净无界限截断损失！推荐直接输出未压扁的 `pre_mean = action_head(feat)`，训练探索 `action = tanh(pre_mean + std * eps)`，确定性推理 `action = tanh(pre_mean)`！）。
   - 世界模型预测头：`next_obs_pred = world_head(feat)` `[B, 16]`。
7. **Global State Neuromodulation（FiLM，默认关闭）**：零初始化的 `Linear(6, 3*M+1)` 使用电量、低电紧迫度、最大雷达响应、目标可见度、双履带平均绝对速度与预测误差 RMS（首步为零）。输出分别平移 Adaptive-K 阈值、Block-FWP 的 `beta` / `lambda` logits，并将每个模块的读出乘以 `1 + 0.5 * tanh(read_gain)`。休眠模块的冻存状态也参与调制后读出。
8. **跨回合快权重延续**：启用 Block-FWP 后可将上一轮聚合值传入 `initial_state(..., fast_w_base=base)`，按批复制。以分离计算图后的回合末快权重批均值更新 `base = 0.75 * base + 0.25 * mean_fw`，结果限幅至 `[-4, 4]`，首次更新使用零基值。

### 2.3 `step_sparse_cpu(obs, state)` 真正稀疏推理强制要求
- 仅支持单样本 `B = 1`（或逐样本验证）CPU 推理模式（`eval()`，`torch.no_grad()`）。
- 对实际唤醒且完好的模块执行输入投影、接收端消息计算、快权重、局部门控和消息写回。发送端冻存消息仍可参与聚合。消息缩放为固定路由 `1/sqrt(K)`，Adaptive-K `1/sqrt(k_target)`。
- 固定路由使用选中索引，Adaptive-K 从最终硬掩码取索引。没有存活接收模块时直接读出。
- **硬验收门槛**：随机输入与连续 32 步序列上，`step_sparse_cpu` 与 `step`（`eval()` 模式）输出动作和状态的最大绝对误差 `max_abs_diff < 1e-5`（float32）。

---

## 3. `baselines.py` — 公平对照基线

1. **`DenseGRU`**：
   - 使用完全相同的 4 路模态编码器（4×16=64 维输入）。
   - 单层标准 `nn.GRUCell(64, H_dense)`，其中 `H_dense` 自动或按公式匹配，使 `DenseGRU` **总可训练参数量与 `FreeTopoCAN` 误差在 `±5%` 以内**（且打印双方精确参数量）。
   - 相同的策略动作头与世界模型预测头。
   - 支持 `lesion_mask`（长度为 `M=16`，将 `H_dense` 均分为 16 个连续块，把对应块的隐藏状态置零，用于公平对比双分离损毁实验）。
2. **`FixedRandomSparseCAN`**：
   - 与 `FreeTopoCAN` 同构参数量与计算流，但**冻结**随机初始化的白质连接掩码 `A`（密度匹配 `FreeTopoCAN` 典型目标稀疏度，如约 25%–30%）和随机固定感觉/读出/静态伪随机路由，验证“后天自组织演化拓扑”相对“先天固定随机稀疏拓扑”的真实贡献。

---

## 4. `train_compare.py` — 对照训练管线

- 统一使用 `torch.optim.AdamW` + 梯度裁剪（`clip_grad_norm_ = 1.0`），相同数据种子流、相同批量 `B` 与迭代步数。
- 支持 CLI 参数：`--output <dir> --seeds 0 1 --steps <N> --batch-size <B> --models freetopo dense_gru fixed_sparse`。
- 可选参数为 `--adaptive-k --k-min 2 --k-max 8 --k-target 4.0 --global-mod --collision-weight 5.0`。训练和评估记录确定性平均唤醒数 `mean_awake_k`。
- 训练日志每阶段输出：`goal_loss`, `collision_loss`, `battery_loss`, `world_loss`, 稀疏度 (`A_density`, `E_density`, `R_density`), 唤醒微柱使用率范围 (`min_usage`, `max_usage`), 以及单次评估关键指标 (`reached_goal`, `avoided_collision`, `occluded_reach_rate`, `low_bat_charge_rate`)。
- 保存每模型每粒子的 `checkpoint.pt`、`history.json`、精确参数量与训练耗时到 `runs/<run_name>/<model>_seed<s >/ `。

---

## 5. `brain_audit.py` — 四大硬核脑科学审计与中文可视化报告

读取已训练的 `runs/<run_name>`（多模型多种子），在**未见评估种子**上运行 4 项审计，生成 `summary.json` 和内嵌高清图表的中文 `report-cn.html`：

1. **脑区功能图谱（Functional Atlas）**：
   - 提取 `E`（4×16 模态亲和度）、`A`（16×16 慢白质连接密度与小世界/度分布统计）、`R`（读出亲和度）、演化后的时间常数 `tau_m = 1 / alpha_m`，以及在评估轨迹上统计每个微柱对 4 种行为期（巡航/避障/云台搜索/遮挡记忆/低电充电）的平均唤醒率矩阵，绘制热力图与拓扑连接图。
2. **双分离损毁实验（Double-Dissociation Lesion Test）**：
   - 设计 4 组独立功能评估探针批量（每项固定评估 64 条独立测试回合）：
     1. `avoidance`：高障碍密度避障通过率；
     2. `gimbal_scan`：非遮挡但目标初始在身后的云台搜索锁定率；
     3. `occluded_memory`：含遮挡窗口回合的遮挡期后抵达率；
     4. `low_bat_charge`：低初始电量（`0.28–0.40`）回合的充电站回充率。
   - 逐一静默 `m = 0..15` 共 16 个微柱（`DenseGRU` 同样逐一静默 16 个均分神经元块，`FixedRandomSparseCAN` 同样静默 16 块），计算 16×4 的**能力相对掉分矩阵** `drop[m, cap]`。
   - 计算定量的**双分离专精指数（Specialization / Double-Dissociation Score）**：
     - 对每项能力 `c`，取掉分最大的前 2 个微柱对其余 3 项能力的“专一选择性比值”与归一化行熵/基尼系数均值（如 `selectivity = mean_c (max_m drop[m,c] - mean_{c'!=c} drop[m*, c'])` 及跨功能行分离度），白纸黑字比较 `FreeTopoCAN` vs `DenseGRU` vs `FixedRandomSparseCAN`。
3. **单线程 CPU 真实壁钟耗时与数值等价验收**：
   - 原生输入格式 `AGTCBN03` 使用 `<8s15I` 并紧接一个 float32 消息缩放值。预测误差权重之后按开启项写阈值、FiLM 权重和偏置。原生读取兼容 `AGTCBN01/02`，报告平均及最大唤醒数。Adaptive-K 的稀疏 MAC 估算使用 160 步完好轨迹的实际平均唤醒数。
   - 强制 `torch.set_num_threads(1)`，`batch = 1`，连续运行 256 步 × 50 轮（先热身 10 轮），分别测量：
     - `FreeTopoCAN.step_sparse_cpu`（真正只算 `K` 个唤醒微柱）的中位耗时（ms）与 P95 耗时（ms）；
     - `FreeTopoCAN.step`（全图推理参考）的中位/P95 耗时；
     - `DenseGRU` 的中位/P95 耗时；
     - 同步记录 `step_sparse_cpu` 与 `step` 之间的 `max_abs_diff`，必须 `< 1e-5`。
4. **规则反转与不对称阻力持续适应（Continual Adaptation & Retention）**：
   - 从已训练检查点分叉，在保留 50% 原有避障/低电回充样本 + 50% **新规则（`rule_A <-> rule_B` 语义互换）+ 左轮牵引降至 `0.55x`** 的环境下，仅在线适应 60 步：
     - `FreeTopoCAN` 测试只微调活跃路由/读出+活跃微柱（或全参数微调对比），`DenseGRU` 同样在完全一致的适应数据与步数下微调 60 步。
     - 在独立留出集上同时测量：**新规则+跛行下的目标抵达率**（新技能适应）与**原有避障率/低电回充率**（旧技能抗遗忘保留）。
   - `protected_adapt` 使用正常和低电各 16 个回合的唤醒率差识别低电专精模块。交替用新旧规则适应，按当前唤醒率和低电专精度缩放模块梯度，锚定路由、动作头和专精模块权重。以相同场景种子测量适应前后，并报告专精模块平均梯度抑制幅度。
   - `online_fwp_probe` 在同种子的规则互换、左侧牵引 0.55 场景重复 5 轮，每轮 96 步。仅延续聚合快权重，记录每轮抵达率和回充率。两项探针写入 `summary.json` 与 `report-cn.html`。

---

## 6. `test_freetopo_can.py` — 单元测试清单

使用标准库 `unittest`，必须全部通过：
1. `MicroAGTC` 向量化物理、云台 FOV 边界、遮挡窗口全黑、电量耗尽停摆、全流程反向传播梯度有限性；
2. `FreeTopoCAN` 维度、恰好 `K` 个唤醒微柱、休眠微柱状态严格逐元素不变（`torch.equal`）、`lesion_mask` 真正静默目标微柱；
3. `step_sparse_cpu` 与 `step` 在单步和 32 步序列上的数值一致性（`max_abs_diff < 1e-5`）；
4. `DenseGRU` 与 `FreeTopoCAN` 参数量匹配检查（误差 `<= 5%`）；
5. 端到端 10 步训练冒烟测试（loss 有限、权重更新、无 NaN/Inf）；
6. 组合扩展的 160 步稀疏等价性、96 步梯度、原生二进制布局、快权重跨回合聚合与保护适应审计。
