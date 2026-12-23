# Thousand Brains Clean v1（历史归档）

- **状态**：千脑统一皮层网格早期基线（`TBNet-Clean` 与 `TBNet-Clean-Fixed12`）实现源码归档，完整基准方法与对比记录后续由 `OmniTopo v1` 接续。
- **受控文件**：
  - [clean_model.py](clean_model.py)：基础皮层模型与经济调度定义
  - [clean_run.py](clean_run.py)：名义输入配对 PPO 训练入口
  - [clean_evaluate.py](clean_evaluate.py)：多工况评估脚本
  - [clean_guard.py](clean_guard.py)：异常输入防护逻辑
  - [clean_tour.py](clean_tour.py)：多阶段巡游评测脚本
- **离线声明**：历史离线研究代码归档，RK3588 实板验收待完成。
