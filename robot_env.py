import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import math
import os
import time


class RoBots(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, reward_type="cos", render=True):
        super().__init__()

        self.reward_type = reward_type
        self.render_mode = render

        # Action and observation spaces
        self.action_space = spaces.Box(low=-5, high=5, shape=(1,), dtype=float)
        self.observation_space = spaces.Box(low=-10, high=10, shape=(2,), dtype=float)

        self.max_steps = 2000
        self.elapsed_steps = 0

        if self.render_mode:
            self.physicsClient = p.connect(p.GUI)
        else:
            self.physicsClient = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())

    # ----------------------------------------------------------------------
    # RESET
    # ----------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        p.setTimeStep(0.01)

        p.loadURDF("plane.urdf")

        path = os.path.abspath(os.path.dirname(__file__))
        self.botId = p.loadURDF(
            os.path.join(path, "robot.urdf"),
            [0, 0, 0.001]
        )

        if self.render_mode:
            p.resetDebugVisualizerCamera(
                cameraDistance=1,
                cameraYaw=0,
                cameraPitch=-30,
                cameraTargetPosition=[0, 0, 0.2]
            )

        self.elapsed_steps = 0

        obs = self._get_obs()
        info = {}

        return obs, info

    # ----------------------------------------------------------------------
    # OBSERVATION
    # ----------------------------------------------------------------------
    def _get_obs(self):
        _, orn = p.getBasePositionAndOrientation(self.botId)
        angle = p.getEulerFromQuaternion(orn)[0]
        ang_vel = p.getBaseVelocity(self.botId)[1][0]
        return [angle, ang_vel]

    # ----------------------------------------------------------------------
    # STEP
    # ----------------------------------------------------------------------
    def step(self, action):
        torque = float(action[0])

        # Apply torque
        p.setJointMotorControl2(self.botId, 0, p.TORQUE_CONTROL, force=torque)
        p.setJointMotorControl2(self.botId, 1, p.TORQUE_CONTROL, force=torque)
        p.stepSimulation()

        obs = self._get_obs()
        angle, ang_vel = obs

        # -------- REWARD SEÇİMİ --------
        if self.reward_type == "cos":
            reward = math.cos(angle)

        elif self.reward_type == "shaped":
            reward = (
                math.cos(angle)
                - 0.01 * abs(ang_vel)
                - 0.001 * abs(torque)
            )

        else:
            raise ValueError("reward_type must be 'cos' or 'shaped'")

        self.elapsed_steps += 1

        terminated = abs(angle) > math.radians(45)
        truncated = self.elapsed_steps >= self.max_steps

        info = {
            "angle": angle,
            "angular_velocity": ang_vel,
            "torque": torque
        }

        return obs, reward, terminated, truncated, info

    # ----------------------------------------------------------------------
    # RENDER
    # ----------------------------------------------------------------------
    def render(self):
        if self.render_mode:
            time.sleep(0.01)

    # ----------------------------------------------------------------------
    # CLOSE
    # ----------------------------------------------------------------------
    def close(self):
        p.disconnect()
