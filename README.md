# UR5e + Robotiq 2F-85 MuJoCo RL

这个项目用于学习和搭建 UR5e + Robotiq 2F-85 的 MuJoCo / Gymnasium / Stable-Baselines3 强化学习任务。

当前阶段重点不是直接训练完整抓取，而是先把真实机械臂模型、夹爪、场景和 Gym 环境逐步接起来。

## 当前内容

```text
05_ur5e_mujoco/
├── assets/              # UR5e 和 Robotiq 的 mesh 文件
├── ur5e_2f85.xml         # UR5e + Robotiq 2F-85 组合模型
├── scene.xml             # 场景文件，include 机器人模型并添加地面/光照
├── ur5/
│   ├── __init__.py       # Gymnasium 环境注册
│   └── envs/
│       ├── __init__.py
│       └── catch_env.py  # 后续实现 Gymnasium 环境
├── scripts/
│   ├── inspect_model.py
│   ├── train.py
│   └── eval.py
└── runs/                 # 训练输出，后续应加入 .gitignore
```

## 模型来源

当前模型主要参考 MuJoCo Menagerie：

- Universal Robots UR5e
- Robotiq 2F-85

`ur5e_2f85.xml` 负责组合机器人本体和夹爪。`scene.xml` 负责添加地面、光照、相机、桌子、物体等任务场景元素。

## 当前模型检查

可以先用下面的命令确认 XML 能被 MuJoCo 加载：

```bash
python -c "import mujoco; m = mujoco.MjModel.from_xml_path('scene.xml'); print(m.nq, m.nv, m.nu, m.nsite)"
```

当前模型预期大致为：

```text
nq = 14
nv = 14
nu = 7
sites: attachment_site, pinch
```

其中：

- `attachment_site` 是 UR5e wrist 末端参考点
- `pinch` 是 Robotiq 夹爪中心参考点
- 前 6 个 actuator 控制 UR5e 关节
- 第 7 个 actuator 控制 Robotiq 夹爪

## 开发路线

建议按下面顺序推进：

```text
1. inspect_model.py：检查 joints / actuators / sites / keyframe
2. scene.xml：添加桌子、物体、目标点
3. catch_env.py：先实现最小 pinch reach 环境
4. inspect_env.py：检查 reset / step / obs / reward / info
5. train.py：用 PPO 或 SAC 训练 reach
6. eval.py：加载模型并渲染评估
7. 再逐步加入 pre-grasp / contact / lift / place
```

第一版 Gym 任务建议只做：

```text
目标：让 Robotiq 的 pinch site 到达随机 target site
reward = -distance(pinch, target)
success = distance < threshold
```

不要一开始直接做完整 pick-and-place。完整任务应该在 reach、pre-grasp、contact、lift 都跑通后再加。

