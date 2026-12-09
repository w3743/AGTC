# AGTC 仿真迁移与目录整理台账

本台账记录将分散在仓库各处的仿真/底盘定义统一收口至 [算法/gazebo仿真](README.md) 时的目录分工、迁移映射与冻结边界。

## 1. 算法目录分工总览

| 目录 | 定位 | 状态 | 处理原则 |
|---|---|---|---|
| [算法/gazebo仿真](README.md) | **当前主力统一仿真与防翻车研究目录** | **现行（Active）** | 收口 AGTC 30 kg 履带底盘 SDF/MJCF、Gazebo Jetty 复杂地形、Force-Angle CBF 安全滤波与非对称安全 RL 训练/评估 |
| [算法/仿真训练环境](../仿真训练环境/README.md) | 历史 Isaac Sim / Isaac Lab / Newton Native V2 训练栈 | **历史归档参考** | 保留全部冻结协议（`PROTOCOL_NATIVE_V2.md`）、源码快照、CAN 黄金向量与测试，不删改 |
| [算法/田间双目行为规划仿真](../田间双目行为规划仿真/README.md) | 开发机 MuJoCo 麦田双目建图与局部规划工作台 | **独立演示保留** | 保留原 `offroad_server.py`、`chassis.xml` 及随附 `.pt` 检查点不动；其底盘尺寸与视觉参数已同步移植到本目录 |
| [算法/脑区网络研究](../脑区网络研究/README.md) | NeuroField 架构研究与离线审计 | **受保护研究线** | 严格只读，不改动任何实验与源码 |
| [算法/视觉算法](../视觉算法/README.md) / [定位算法](../定位算法/README.md) / [RK3588平台](../RK3588平台/README.md) | 双目视觉 C++ 候选、定位与板端资料 | **独立模块保留** | 保持现有接口与 [车载软件性能优化计划](../车载软件性能优化计划.md) |
| [算法/rnn研究](../rnn研究/README.md) / [局部神经元MNIST实验](../局部神经元MNIST实验/README.md) | 早期研究原型 | **历史研究保留** | 保持原位不动 |

## 2. 底盘与参数迁移来源对照

| 目标文件 | 迁移来源 | 一致性说明 |
|---|---|---|
| [agtc_rover/model.sdf](models/agtc_rover/model.sdf) | [机械/参数基线.json](../../机械/参数基线.json)、[assets.py](../仿真训练环境/isaac_field/assets.py)、[chassis.xml](../田间双目行为规划仿真/chassis.xml) | 总重 `30.0 kg`（底盘 `25.9 kg` + 14 负重轮×`0.25 kg` + 2 前导轮×`0.25 kg` + 双轴云台 `0.10 kg`）、履带中心距 `0.41 m`、最外宽 `0.47 m`、轮径 `0.045 m`、双目基线 `0.0962866 m`、`67°` FOV |
| [agtc_rover_mujoco.xml](models/agtc_rover_mujoco.xml) | 同上 | 同款 30 kg / 16 轮 / 双轴云台几何与质量分布，适配 `2 ms` 隐式积分与 6 类复杂高程地形高速并行采样 |
| [run_gazebo.sh](scripts/run_gazebo.sh) | `/root/agtc-gazebo/run_gazebo.sh`（WSL2 宿主机旧路径） | 迁入仓库版本控制，统一挂载 `/workspace/算法/gazebo仿真/{models,worlds}` 与 `/root/.gz/fuel`；原路径改为薄转发脚本 |
| [onboard_cbf/fa_cbf_filter.hpp](onboard_cbf/fa_cbf_filter.hpp) | [rollover/stability.py](rollover/stability.py) | 按仓库 [AGENTS.md](../../AGENTS.md) 车载语言约束，以零堆分配 C++20 实现动态力角 CBF 护栏并与 Python 逐值差分对拍 |
