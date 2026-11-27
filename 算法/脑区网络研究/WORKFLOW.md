# Codex 协同研发工作流与模型选型策略

本工作流旨在最小化 Google 模型调用额度，将编码、单元测试、训练执行、脑科学审计及中文可视化报告生成全部委派给本地 **Codex CLI** 执行。

## 1. 本地验证环境

- **Codex 可执行文件**：
  `C:\Program Files\WindowsApps\OpenAI.Codex_26.1120.5083.0_arm64__2p2nqsd0c76g0\app\resources\codex.exe`
- **Python 解释器**：
  `c:\pinoeer\AGTC\算法\rnn研究\.venv\Scripts\python.exe`
  （Python 3.12.14，PyTorch 2.14.1+cpu，NumPy 2.5.4，matplotlib；无本地 WSL 发行版，勿尝试安装 CUDA Python）
- **PowerShell 非交互调用标准模板**：
  ```powershell
  [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
  $codex = 'C:\Program Files\WindowsApps\OpenAI.Codex_26.1120.5083.0_arm64__2p2nqsd0c76g0\app\resources\codex.exe'
  Get-Content -Raw -Encoding UTF8 '<prompt_file>' | & $codex exec `
    -m '<model>' `
    -c 'model_reasoning_effort="<effort>"' `
    -s workspace-write `
    -C 'c:\pinoeer\AGTC' `
    -o '<last_msg_file>' -
  ```

## 2. 评测驱动的性价比模型与思考强度分层

依据 Artificial Analysis 与 OpenAI 6.2 定价及推理长度缩放评测（`gpt-6.2-astra`: $8/$40 per 1M in/out；`gpt-6.2-sol`: $2/$10；`gpt-6-luna`: ~$0.10/$0.50；将推理强度升至 `max` 会使输出 token 膨胀约 10 倍，且在代码智能体评测上相对 `medium/high` 的边际收益远低于成本增幅）：

| 阶段 | 任务内容 | 指定模型 | 思考强度 | 选型依据 |
| --- | --- | --- | --- | --- |
| **Stage 1** | 核心实现：`micro_agtc.py`、`freetopo_can.py`、`baselines.py`、`train_compare.py` 及 20 步冒烟 | `gpt-6.2-sol` | `medium` | 仅需 `gpt-6.2-astra` 约 1/4 成本即可提供接近前沿的 PyTorch 工程代码质量；在已有明确 `SPEC.md` 约束下，`medium` 推理足以一次写对张量广播与稀疏切片，避免无谓消耗思考 token。 |
| **Stage 2** | 单元测试与审计流水线：`test_freetopo_can.py`、`brain_audit.py`（4 项审计 + matplotlib 绘图 + 中文 HTML 报告） | `gpt-6-luna` | `medium` | 单价仅约为 `gpt-6.2-sol` 的 1/20，非常适合规范明确的单元测试、统计汇总、绘图与 HTML 报告模板代码。 |
| **Stage 3** | 对照训练调优、运行 `pilot_v1` 多种子对照实验、全套脑科学审计与全量单测回归 | `gpt-6.2-sol` | `medium` | 需要根据实时训练曲线做理性调参判断与数值稳定性排错，`gpt-6.2-sol`（`medium`）在决策精度与成本间最优。 |

### 升级护栏（Escalation Guardrails）
- **Luna 兜底**：若 Stage 2 中 `gpt-6-luna` 连续两次无法解决某个 PyTorch 测试或数值对齐细节，立即切换为 `gpt-6.2-sol`（`medium`）定向修复，不让低端模型空转重试。
- **Sol 升级**：仅当 Stage 3 出现 `medium` 无法在一次排查中定位的梯度爆炸/路由坍塌时，才允许局部升至 `gpt-6.2-sol`（`high`）。
- **Astra 严控**：`gpt-6.2-astra`（仅 `medium` 或 `high`，禁用 `max`/`ultra`）仅保留给完整审计出现反直觉阴性结果后的深度科学归因。

## 3. 阶段验收门禁

1. **Stage 1 门禁**：20 步训练冒烟完成且损失下降、梯度全有限、参数量匹配误差 `<= 5%`、`step_sparse_cpu` 数值误差 `< 1e-5`。
2. **Stage 2 门禁**：`python -m unittest -v test_freetopo_can.py` 全部通过；1 种子冒烟审计成功生成 `summary.json`、`report-cn.html` 及 PNG 图表。
3. **Stage 3 门禁**：完成至少 2 个独立种子的 `FreeTopoCAN` vs `DenseGRU` vs `FixedRandomSparseCAN` 训练对照及全部 4 项审计，且代码定稿后 `unittest` 全数重跑通过。
