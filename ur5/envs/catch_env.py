from pathlib import Path
import gymnasium as gym
import mujoco
import numpy as np
#导入空间定义工具
from gymnasium import spaces
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer

#Path(__file__)就是当前文件路径   .resolve()把路径转换成绝对路径    .parents[2]表示往上找第 3 层父目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
XML_PATH = PROJECT_ROOT / "scene.xml"



#这些名字必须和 XML 里的 joint 名字一模一样
ARM_JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

PINCH_SITE_NAME = "pinch"
OBJECT_SITE_NAME = "object_site"
GOAL_SITE_NAME = "goal_site"
OBJECT_JOINT_NAME = "object_freejoint"
GOAL_BODY_NAME = "goal"
HOME_KEY_NAME = "home"

ARM_ACTUATOR_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
]
GRIPPER_ACTUATOR_NAME = "fingers_actuator"


DEFAULT_CAMERA_CONFIG = {
    "distance": 1.4,
    "azimuth": 135.0,
    #负数一般表示从上往下看。
    "elevation": -30.0,
    #表示相机看向哪个点。
    "lookat": np.array([0.35, 0.0, 0.35]),
}


class MyUr5eEnv(gym.Env):
    """UR5e + Robotiq 2F85 抓取任务环境骨架。"""

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 20,
    }

    def __init__(
        self,
        render_mode=None,
        frame_skip=10,
        distance_threshold=0.08,
        action_scale=0.03,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.frame_skip = frame_skip
        self.distance_threshold = distance_threshold
        self.action_scale = action_scale
        self.model_path = XML_PATH

        # TODO：加载 MuJoCo 模型和 data。
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)

        # TODO：创建 MujocoRenderer。
        self.mujoco_renderer = MujocoRenderer(
            self.model,
            self.data,
            default_cam_config= DEFAULT_CAMERA_CONFIG
        )
        # TODO：把 joint/site/body/actuator/keyframe 的名字转换成 id。
        
        #np.array([...], dtype=np.int32)把 Python 列表转换成 NumPy 数组，并且里面的元素类型是 32 位整数。
        self.arm_joint_ids = np.array(
            [
                #在 self.model 里面，寻找一个类型为 JOINT 的对象，它的名字是 name，然后返回它的 id。
                #Python 的列表推导式。
                mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,name)
                for name in ARM_JOINT_NAMES
            ],
            dtype= np.int32
        )
        if np.any(self.arm_joint_ids < 0):
            raise ValueError(f"找不到某些机械臂关节：{ARM_JOINT_NAMES}")

        #找的是物体的关节：
        self.object_joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            OBJECT_JOINT_NAME,
        )
        if self.object_joint_id < 0:
            raise ValueError(f"找不到物体 freejoint：{OBJECT_JOINT_NAME}")

        
        self.pinch_site_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_SITE,
            PINCH_SITE_NAME,
        )
        self.object_site_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_SITE,
            OBJECT_SITE_NAME,
        )
        self.goal_site_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_SITE,
            GOAL_SITE_NAME,
        )
        if min(self.pinch_site_id, self.object_site_id, self.goal_site_id) < 0:
            raise ValueError("找不到 pinch/object/goal 里面的某个 site")

        
        self.goal_body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            GOAL_BODY_NAME,
        )

        #body id 和 mocap id 不是同一个东西。
        #所以要通过：  self.model.body_mocapid[body_id]  把 body id 转成 mocap id。
        if self.goal_body_id < 0:
            raise ValueError(f"找不到目标 body：{GOAL_BODY_NAME}")
        self.goal_mocap_id = self.model.body_mocapid[self.goal_body_id]
        if self.goal_mocap_id < 0:
            raise ValueError(f"{GOAL_BODY_NAME} 不是 mocap body")

        
        self.home_key_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_KEY,
            HOME_KEY_NAME,
        )
        if self.home_key_id < 0:
            raise ValueError(f"找不到 keyframe：{HOME_KEY_NAME}")

        
        self.arm_actuator_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                for name in ARM_ACTUATOR_NAMES
            ],
            dtype=np.int32,
        )
        if np.any(self.arm_actuator_ids < 0):
            raise ValueError(f"找不到某些机械臂 actuator：{ARM_ACTUATOR_NAMES}")

        self.gripper_actuator_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            GRIPPER_ACTUATOR_NAME,
        )
        if self.gripper_actuator_id < 0:
            raise ValueError(f"找不到夹爪 actuator：{GRIPPER_ACTUATOR_NAME}")

        # TODO：保存 qpos/qvel/ctrl 的关键下标。
        #self.data.qpos 是 MuJoCo 里的广义位置数组。    里面放所有关节的位置。
        #self.data.qvel 是广义速度数组。               里面放所有自由度的速度。
        #普通 hinge joint 占 1 个 qvel。      freejoint 占 6 个 qvel。
        #self.model.jnt_qposadr  表示每个 joint 在 qpos 数组里的起始下标。


        self.arm_qpos_ids = self.model.jnt_qposadr[self.arm_joint_ids]
        self.arm_qvel_ids = self.model.jnt_dofadr[self.arm_joint_ids]

        self.object_qpos_id = int(self.model.jnt_qposadr[self.object_joint_id])
        self.object_qvel_id = int(self.model.jnt_dofadr[self.object_joint_id])
        self.object_qpos_slice = slice(self.object_qpos_id, self.object_qpos_id + 7)
        self.object_qvel_slice = slice(self.object_qvel_id, self.object_qvel_id + 6)

        #self.model.actuator_ctrlrange 是所有 actuator 的控制范围。
        ctrl_range = self.model.actuator_ctrlrange.astype(np.float64)
        self.ctrl_low = ctrl_range[:,0]
        self.ctrl_high = ctrl_range[:,1]

        #单独取机械臂和夹爪的控制范围
        self.arm_ctrl_low = self.ctrl_low[self.arm_actuator_ids]
        self.arm_ctrl_high = self.ctrl_high[self.arm_actuator_ids]
        self.gripper_ctrl_low = self.ctrl_low[self.gripper_actuator_id]
        self.gripper_ctrl_high = self.ctrl_high[self.gripper_actuator_id]

        # TODO：定义 action_space，第一版建议 action = [dx, dy, dz, gripper]。
        self.action_space = spaces.Box(
            #表示环境接受一个 4 维连续动作。
            low = -np.ones(4, dtype=np.float32),
            high = np.ones(4, dtype=np.float32),
            dtype = np.float32,
        )
        # TODO：定义 observation_space。
        #spaces.Box表示一个连续空间
        self.observation_space =spaces.Box(
            low = -np.inf,
            high = np.inf,
            shape = (28,),
            dtype= np.float32,
        )

    def render(self):
        # TODO：根据 render_mode 调用 MujocoRenderer。
        if self.render_mode is None:
            return None
        
        return self.mujoco_renderer.render(self.render_mode)

    def reset(self, seed=None, options=None):
        # TODO：调用 super().reset(seed=seed)。
        super().reset(seed=seed)
        # TODO：用 home keyframe 重置机器人和物体初始状态。
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)

        # TODO：随机化 object_freejoint 的 qpos。
        object_position = self._sample_object_position()
        self.data.qpos[self.object_qpos_slice] = np.array(
            [
                object_position[0],
                object_position[1],
                object_position[2],
                1.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float64,
        )
        self.data.qvel[self.object_qvel_slice] = 0.0

        # TODO：随机化 goal mocap 的位置。
        goal_position = self._sample_goal_position()
        self.data.mocap_pos[self.goal_mocap_id] = goal_position
        self.data.mocap_quat[self.goal_mocap_id] = np.array(
            [1.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )

        # TODO：调用 mujoco.mj_forward 刷新派生状态。
        mujoco.mj_forward(self.model,self.data)
        obs = self._get_obs()
        info = self._get_info()
        self.previous_distance = info["distance"]
        if self.render_mode == "human":
            self.render()
        return obs,info

    def step(self, action):
        # TODO：检查并裁剪 action。
        if np.array(action).shape != self.action_space.shape:
            raise ValueError("Action dimension mismatch")
        action = np.asarray(action,dtype = np.float32)

        action = np.clip(action, self.action_space.low,self.action_space.high)
        # TODO：把 action[:3] 解释成末端位移增量。
        current_pinch_position = self.data.site_xpos[self.pinch_site_id].copy()
        target_pos = current_pinch_position + self.action_scale * action[:3].astype(np.float64)
        #加 workspace 裁剪，防止目标跑到离谱位置
        target_pos = np.clip(
            target_pos,
            np.array([-0.2, -0.6, 0.4]),
            np.array([0.8, 0.6, 0.8]),
        )

        # TODO：用 IK 把末端目标位置转换成 6 个机械臂关节控制目标。
        arm_target_qpos = self._solve_ik(target_pos)
        arm_target_qpos = np.clip(
            arm_target_qpos,
            self.arm_ctrl_low,
            self.arm_ctrl_high,
        )
        #写入前 6 个 actuator
        self.data.ctrl[self.arm_actuator_ids] = arm_target_qpos

        # TODO：把 action[3] 转换成夹爪开合控制。
        gripper_normalized = (action[3]+1)/2.0
        gripper_ctrl = self.gripper_ctrl_low + gripper_normalized*(
            self.gripper_ctrl_high - self.gripper_ctrl_low
        )

        # TODO：写入 self.data.ctrl。
        self.data.ctrl[self.gripper_actuator_id] = gripper_ctrl

        # TODO：调用 mujoco.mj_step 推进仿真。
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model,self.data)
        # TODO：计算 obs、info、reward、terminated、truncated。
        obs = self._get_obs()
        info = self._get_info()
        reward = self._compute_reward(info,action)
        terminated = bool(info["is_success"])
        truncated = False
        if self.render_mode == "human":
            self.render()
        # TODO：返回 obs, reward, terminated, truncated, info。
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        # TODO：读取机械臂 qpos/qvel。
        qpos = self.data.qpos[self.arm_qpos_ids].copy()
        qvel = self.data.qvel[self.arm_qvel_ids].copy()
        # TODO：读取 pinch、object、goal 的世界坐标。
        pinch_position = self.data.site_xpos[self.pinch_site_id].copy()
        object_position = self.data.site_xpos[self.object_site_id].copy()
        goal_position = self.data.site_xpos[self.goal_site_id].copy()
        pinch_to_object = object_position - pinch_position
        object_to_goal = goal_position - object_position
        gripper_ctrl = self.data.ctrl[self.gripper_actuator_id]
        gripper_state = np.array(
            [
                (gripper_ctrl - self.gripper_ctrl_low)
                / (self.gripper_ctrl_high - self.gripper_ctrl_low)
            ],
            dtype=np.float64,
        )
        # TODO：拼接成一维 np.float32 observation。
        obs = np.concatenate(
            [
                qpos,
                qvel,
                pinch_position,
                object_position,
                goal_position,
                pinch_to_object,
                object_to_goal,
                gripper_state,
            ]
        ).astype(np.float32)
        return obs

    def _get_info(self):
        pinch_position = self.data.site_xpos[self.pinch_site_id].copy()
        object_position = self.data.site_xpos[self.object_site_id].copy()
        goal_position = self.data.site_xpos[self.goal_site_id].copy()
        # TODO：计算 pinch 到 object 的距离。
        distance_pinch_object = float(np.linalg.norm(object_position - pinch_position))
        # TODO：计算 object 到 goal 的距离。
        distance_object_goal = float(np.linalg.norm(goal_position - object_position))
        is_success = distance_pinch_object < self.distance_threshold
        # TODO：返回调试用 info
        info = {
            "pinch_to_object_distance" : distance_pinch_object,
            "object_to_goal_distance" : distance_object_goal,
            #两个常用字段 distance 和 is_sucess   后面reward和terminated可以直接用
            "distance" : distance_pinch_object,
            "is_success": is_success, 

        }
        return info
        


    def _compute_reward(self, info, action):
        # TODO：先写最简单版本，例如 -pinch_to_object_distance。
        # TODO：后面再逐步加入接触、抬起、放置等奖励。
        current_distance = info["distance"]
        progress = self.previous_distance - current_distance

        reward = 10*progress 
        if current_distance < 0.20:
            reward += 0.1

        if current_distance < 0.10:
            reward += 0.3
        if info["is_success"]:
            reward += 3.0
        self.previous_distance = current_distance

        return reward
    
    def _solve_ik(self, target_pos):
        # TODO：用 pinch site 的位置误差和 MuJoCo jacobian 求数值 IK。
        qpos = self.data.qpos[self.arm_qpos_ids].copy()
        #阻尼最小二乘里的阻尼系数   作用是：牺牲一点精度换取更加稳定的IK
        damping = 1e-4
        #先拿当前 6 个机械臂关节角，IK 是从当前姿态开始迭代
        for _ in range(10):
            mujoco.mj_forward(self.model,self.data)
            pinch_position = self.data.site_xpos[self.pinch_site_id].copy()
            error = target_pos - pinch_position 

            if np.linalg.norm(error) <1e-3:
                break
            #jacp 是位置jacobian 他描述了每个自由度的速度会让pinch这个site产生怎样的线速度
            #nv表示mujoco中所有广义速度的总维度   dq表示一个小的关节角变化量。
            #jacr 是旋转jacobian， 描述site姿态角速度
            jacp = np.zeros((3,self.model.nv), dtype=np.float64)
            jacr = np.zeros((3,self.model.nv), dtype=np.float64)
            
            #让mujoco计算pinch这个site在当前姿态下的jacobian
            mujoco.mj_jacSite(
                self.model,
                self.data,
                jacp,
                jacr,
                self.pinch_site_id,
            )
            #只取机械臂关节对应的列
            J = jacp[:,self.arm_qvel_ids]

            #这是阻尼最小二乘 IK   np.
            #J.T表示J的转秩      np.eye（3）表示生成了3*3的单位矩阵
            #np.linalg.solve(A,error)表示求解线性方程： A @ x = error
            dq = J.T @ np.linalg.solve(
                J @J.T + damping * np.eye(3),
                error,
            )
            
            dq = np.clip(dq, -0.05, 0.05)
            qpos = dq + qpos
            #更新 qpos 后，最好也裁剪一下
            qpos = np.clip(qpos, self.arm_ctrl_low, self.arm_ctrl_high)
            #这一步只是 IK 内部临时更新状态，用来继续算下一轮误差。
            self.data.qpos[self.arm_qpos_ids] = qpos
            
        # TODO：返回 6 个机械臂关节的目标 qpos。
        return qpos


    def _sample_object_position(self):
        # TODO：在桌面上的合理范围内随机采样小球位置。
        return np.array(
            [
                self.np_random.uniform(0.35, 0.65),
                self.np_random.uniform(-0.20, 0.20),
                0.435,
            ],
            dtype=np.float64,
        )

    def _sample_goal_position(self):
        # TODO：在桌面上的合理范围内随机采样目标点位置。
        return np.array(
            [
                self.np_random.uniform(0.35, 0.75),
                self.np_random.uniform(-0.25, 0.25),
                0.435,
            ],
            dtype=np.float64,
        )

    def close(self):
        # TODO：关闭 MujocoRenderer。
        self.mujoco_renderer.close()
