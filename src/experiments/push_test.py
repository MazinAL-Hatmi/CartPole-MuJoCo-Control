import time
import numpy as np
import mujoco.viewer

from src.sim.env import CartPoleEnv
from src.control.pd import PDController, PDGains
from src.control.lqr import build_lqr_from_mujoco


def run_with_push(
    env: CartPoleEnv,
    controller,
    tag: str,
    push_time_s: float = 10.0,
    push_duration_s: float = 0.15,
    push_force_n: float = 15.0,
    push_body: str = "cart",
    duration_s: float = 20.0,
):
    dt = float(env.model.opt.timestep)
    steps = int(duration_s / dt)

    body_id = env.model.body(push_body).id

    states = np.zeros((steps, 4), dtype=float)
    controls = np.zeros((steps,), dtype=float)

    push_on_printed = False
    push_off_printed = False

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for k in range(steps):
            if not viewer.is_running():
                break

            t = k * dt

            # Clear all external forces each step (MuJoCo does not reset them automatically)
            env.data.xfrc_applied[:, :] = 0.0
            # Apply push only within the specified time window
            pushing = (push_time_s <= t < (push_time_s + push_duration_s))

            if pushing:
                env.data.xfrc_applied[body_id, 0] = push_force_n  # Apply force in +X direction
                if not push_on_printed:
                    print(f"[{tag}] PUSH ON at t={t:.2f}s (F={push_force_n}N on {push_body})")
                    push_on_printed = True
            else:
                if push_on_printed and not push_off_printed and t >= (push_time_s + push_duration_s):
                    print(f"[{tag}] PUSH OFF at t={t:.2f}s")
                    push_off_printed = True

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

    print(f"=== {tag} PUSH test summary ===")
    print(
        f"push: body={push_body}, F={push_force_n}N, at t=[{push_time_s},{push_time_s + push_duration_s}]s"
    )
    print(f"theta RMSE (rad): {np.sqrt(np.mean(theta**2)):.4f}")
    print(f"max |theta| (rad): {np.max(np.abs(theta)):.4f}")
    print(f"max |x| (m):      {np.max(np.abs(x)):.4f}")
    print(f"max |u|:          {np.max(np.abs(u)):.4f}")
    print(f"control effort ∑u²: {np.sum(u**2):.2f}")

    np.savez(f"{tag.lower()}_push_log.npz", states=states[:n], controls=controls[:n], dt=dt)
    print(f"saved: {tag.lower()}_push_log.npz")


def main():
    print("Starting push_test... (two runs: PD then LQR)")

    env = CartPoleEnv()

    pd = PDController(
        PDGains(
            k_theta=80.0,
            k_theta_dot=14.0,
            k_x=1.5,
            k_x_dot=3.0,
            u_max=20.0,
        )
    )

    lqr = build_lqr_from_mujoco(env.model, u_max=20.0)

    # Requested push settings
    PUSH_FORCE = 15.0
    PUSH_DUR = 0.15
    PUSH_TIME = 10.0
    TOTAL_TIME = 20.0
    PUSH_BODY = "cart"

    print("Run 1/2: PD")
    env.reset(angle=0.25)
    run_with_push(
        env,
        pd,
        tag="PD",
        push_time_s=PUSH_TIME,
        push_duration_s=PUSH_DUR,
        push_force_n=PUSH_FORCE,
        push_body=PUSH_BODY,
        duration_s=TOTAL_TIME,
    )

    print("Run 2/2: LQR")
    env.reset(angle=0.25)
    run_with_push(
        env,
        lqr,
        tag="LQR",
        push_time_s=PUSH_TIME,
        push_duration_s=PUSH_DUR,
        push_force_n=PUSH_FORCE,
        push_body=PUSH_BODY,
        duration_s=TOTAL_TIME,
    )


if __name__ == "__main__":
    main()