# Thousand Brains v2（历史归档）

- **状态**：千脑传感器运动皮层网格 v2（`TBNet-v2` 与 `TBNet-v2-FixedDense`）探索代码归档，基于 `clean_run.py` 配对训练框架扩展，后续研究已转向 [OmniTopo v1](../omnitopo_v1/README.md) 与 [NeuroField v4](../neurofield_v4/README.md)。
- **受控文件**：
  - [v2_model.py](v2_model.py) · [v2_forward.py](v2_forward.py)：核心网络与前向推理定义
  - [v2_run.py](v2_run.py) · [v2_guard.py](v2_guard.py)：配对 PPO 训练与异常保护逻辑
  - [v2_eval.py](v2_eval.py) · [v2_evaluate.py](v2_evaluate.py) · [v2_tour.py](v2_tour.py)：评测与连续巡游验证脚本
- **离线声明**：历史离线研究代码归档，RK3588 实板验收待完成。
