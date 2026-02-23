import time
import numpy as np
import mujoco.viewer

from src.sim.env import CartPoleEnv
from src.control.lqr import build_lqr_from_mujoco


def main() -> None:
    """
    Runs LQR stabilization experiment for the cart-pole system.
    Linearizes the model around the upright equilibrium and
    logs state and control trajectories for performance evaluation.
    """
    env = CartPoleEnv()

    controller = build_lqr_from_mujoco(env.model, u_max=20.0)

    env.reset(angle=0.25)

    dt = float(env.model.opt.timestep)
    duration_s = 12.0
    steps = int(duration_s / dt)

    states = np.zeros((steps, 4), dtype=float)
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

    print("=== LQR run summary ===")
    print(f"steps recorded: {n}")
    print(f"max |theta| (rad): {np.max(np.abs(theta)):.4f}")
    print(f"max |x| (m):      {np.max(np.abs(x)):.4f}")
    print(f"max |u|:          {np.max(np.abs(u)):.4f}")
    print(f"theta RMSE (rad): {np.sqrt(np.mean(theta**2)):.4f}")
    print(f"control effort ∑u²: {np.sum(u**2):.2f}")

    np.savez("lqr_log.npz", states=states[:n], controls=controls[:n], dt=dt)
    print("saved: lqr_log.npz")


if __name__ == "__main__":
    main()