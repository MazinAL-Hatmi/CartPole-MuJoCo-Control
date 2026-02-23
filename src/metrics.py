import numpy as np


def compute_metrics(states: np.ndarray, u: np.ndarray) -> dict:
    """
    Computes quantitative performance metrics from simulation logs.
    State order: [x, x_dot, theta, theta_dot].
    """
    x = states[:, 0]
    theta = states[:, 2]

    return {
        "theta_rmse(rad)": float(np.sqrt(np.mean(theta**2))),
        "max_abs_theta(rad)": float(np.max(np.abs(theta))),
        "max_abs_x(m)": float(np.max(np.abs(x))),
        "max_abs_u": float(np.max(np.abs(u))),
        "control_effort_sum_u2": float(np.sum(u**2)),
    }