from dataclasses import dataclass

import numpy as np
import mujoco
from scipy import linalg


@dataclass(frozen=True)
class LQRCost:
    # state: [x, x_dot, theta, theta_dot]
    Q: np.ndarray
    R: np.ndarray
    u_max: float = 20.0


def _finite_difference_jacobians(model: mujoco.MjModel, x0: np.ndarray, u0: float, eps: float = 1e-4):
    """
    Compute discrete-time Jacobians A,B around (x0,u0) by finite differences:
        x_{k+1} = f(x_k, u_k)
    """
    data = mujoco.MjData(model)

    def set_state(x: np.ndarray):
        data.qpos[0] = x[0]
        data.qvel[0] = x[1]
        data.qpos[1] = x[2]
        data.qvel[1] = x[3]
        mujoco.mj_forward(model, data)

    def step_once(x: np.ndarray, u: float) -> np.ndarray:
        set_state(x)
        data.ctrl[0] = u
        mujoco.mj_step(model, data)
        return np.array([data.qpos[0], data.qvel[0], data.qpos[1], data.qvel[1]], dtype=float)

    x_next0 = step_once(x0, u0)

    n = x0.shape[0]
    A = np.zeros((n, n), dtype=float)
    B = np.zeros((n, 1), dtype=float)

    for i in range(n):
        dx = np.zeros(n, dtype=float)
        dx[i] = eps
        xp = step_once(x0 + dx, u0)
        xm = step_once(x0 - dx, u0)
        A[:, i] = (xp - xm) / (2 * eps)

    up = step_once(x0, u0 + eps)
    um = step_once(x0, u0 - eps)
    B[:, 0] = (up - um) / (2 * eps)

    return A, B


class LQRController:
    """
    Discrete-time LQR:
        u = -K (x - x_ref)
    """
    def __init__(self, K: np.ndarray, cost: LQRCost, x_ref: np.ndarray | None = None):
        self.K = np.asarray(K, dtype=float)  # shape (1,4)
        self.cost = cost
        self.x_ref = np.zeros(4, dtype=float) if x_ref is None else np.asarray(x_ref, dtype=float)

    def __call__(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        u = -float((self.K @ (x - self.x_ref)).item())

        # clamp
        if u > self.cost.u_max:
            u = self.cost.u_max
        elif u < -self.cost.u_max:
            u = -self.cost.u_max
        return u


def build_lqr_from_mujoco(model: mujoco.MjModel, u_max: float = 20.0) -> LQRController:
    """
    Build LQR around upright equilibrium:
        x0 = [0,0,0,0], u0=0
    """
    x0 = np.zeros(4, dtype=float)
    u0 = 0.0

    A, B = _finite_difference_jacobians(model, x0, u0, eps=1e-4)

    # Reasonable default costs (tunable)
    Q = np.diag([1.0, 0.1, 50.0, 1.0])
    R = np.array([[0.5]])

    # Solve discrete Riccati
    P = linalg.solve_discrete_are(A, B, Q, R)
    K = np.linalg.inv(B.T @ P @ B + R) @ (B.T @ P @ A)

    cost = LQRCost(Q=Q, R=R, u_max=u_max)
    return LQRController(K=K, cost=cost)