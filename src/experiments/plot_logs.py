import numpy as np
import matplotlib.pyplot as plt


def load_log(path: str):
    """
    Loads simulation log (.npz) and reconstructs time vector.
    Expected keys: states, controls, dt.
    """
    d = np.load(path)
    states = d["states"]
    u = d["controls"]
    dt = float(d["dt"])
    t = np.arange(states.shape[0]) * dt
    return t, states, u


def save_and_show(fig, filename):
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    print(f"saved: {filename}")


def main():
    """
    Generates comparison plots for PD and LQR push experiments
    and saves them as PNG files.
    """
    push_time = 10.0

    t_pd, s_pd, u_pd = load_log("pd_push_log.npz")
    t_lqr, s_lqr, u_lqr = load_log("lqr_push_log.npz")

    # 1) Cart position
    fig1 = plt.figure()
    plt.plot(t_pd, s_pd[:, 0], label="PD")
    plt.plot(t_lqr, s_lqr[:, 0], label="LQR")
    plt.axvline(push_time, linestyle="--", label="push @ 10s")
    plt.title("Cart Position x(t)")
    plt.xlabel("time (s)")
    plt.ylabel("x (m)")
    plt.grid(True)
    plt.legend()
    save_and_show(fig1, "plot_x.png")

    # 2) Pole angle
    fig2 = plt.figure()
    plt.plot(t_pd, s_pd[:, 2], label="PD")
    plt.plot(t_lqr, s_lqr[:, 2], label="LQR")
    plt.axvline(push_time, linestyle="--", label="push @ 10s")
    plt.title("Pole Angle θ(t)")
    plt.xlabel("time (s)")
    plt.ylabel("theta (rad)")
    plt.grid(True)
    plt.legend()
    save_and_show(fig2, "plot_theta.png")

    # 3) Control input
    fig3 = plt.figure()
    plt.plot(t_pd, u_pd, label="PD")
    plt.plot(t_lqr, u_lqr, label="LQR")
    plt.axvline(push_time, linestyle="--", label="push @ 10s")
    plt.title("Control Input u(t)")
    plt.xlabel("time (s)")
    plt.ylabel("u")
    plt.grid(True)
    plt.legend()
    save_and_show(fig3, "plot_u.png")

    plt.show()


if __name__ == "__main__":
    main()