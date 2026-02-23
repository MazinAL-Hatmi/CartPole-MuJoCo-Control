import time
import numpy as np
import mujoco.viewer

from src.sim.env import CartPoleEnv
from src.control.pd import PDController, PDGains


def main() -> None:
    """
    Runs PD stabilization experiment for the cart-pole system.
    Logs state trajectory and control input, then prints performance metrics.
    """
    env = CartPoleEnv()

    controller = PDController(
        PDGains(
            k_theta=80.0,
            k_theta_dot=14.0,
            k_x=1.5,
            k_x_dot=3.0,
            u_max=20.0,
        )
    )

    env.reset(angle=0.25)

    dt = float(env.model.opt.timestep)
    duration_s = 12.0
    steps = int(duration_s / dt)

    states = np.zeros((steps, 4), dtype=float)   # [x, x_dot, theta, theta_dot]
    controls = np.zeros((steps,), dtype=float)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for k in range(steps):
            if not viewer.is_running():
                break

            state = np.array(env.get_state(), dtype=float)
            u = float(controller(state))

            states[k] = state
            controls[k] = u

            env.step(u)
            viewer.sync()
            time.sleep(dt)

    n = k + 1
    theta = states[:n, 2]
    x = states[:n, 0]
    u = controls[:n]

    print("=== PD run summary ===")
    print(f"steps recorded: {n}")
    print(f"max |theta| (rad): {np.max(np.abs(theta)):.4f}")
    print(f"max |x| (m):      {np.max(np.abs(x)):.4f}")
    print(f"max |u|:          {np.max(np.abs(u)):.4f}")
    print(f"theta RMSE (rad): {np.sqrt(np.mean(theta**2)):.4f}")
    print(f"control effort ∑u²: {np.sum(u**2):.2f}")

    np.savez("pd_log.npz", states=states[:n], controls=controls[:n], dt=dt)
    print("saved: pd_log.npz")


if __name__ == "__main__":
    main()