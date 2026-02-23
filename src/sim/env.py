from pathlib import Path
import mujoco


class CartPoleEnv:
    def __init__(self):
        xml_path = Path(__file__).resolve().parent / "models" / "cartpole.xml"
        xml_text = xml_path.read_text(encoding="utf-8")

        self.model = mujoco.MjModel.from_xml_string(xml_text)
        self.data = mujoco.MjData(self.model)

    def reset(self, angle: float = 0.2):
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[1] = angle
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def step(self, u: float):
        self.data.ctrl[0] = u
        mujoco.mj_step(self.model, self.data)
        return self.get_state()

    def get_state(self):
        # state = [x, x_dot, theta, theta_dot]
        x = self.data.qpos[0]
        theta = self.data.qpos[1]
        x_dot = self.data.qvel[0]
        theta_dot = self.data.qvel[1]
        return [x, x_dot, theta, theta_dot]