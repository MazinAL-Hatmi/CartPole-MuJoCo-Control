from dataclasses import dataclass


@dataclass(frozen=True)
class PDGains:
    # pole (upright)
    k_theta: float = 80.0
    k_theta_dot: float = 14.0

    # cart centering
    k_x: float = 1.0
    k_x_dot: float = 2.0

    u_max: float = 20.0


class PDController:
    """
    PD on pole angle + PD on cart position to avoid drift:
        u = k_theta*theta + k_theta_dot*theta_dot + k_x*x + k_x_dot*x_dot
    """
    def __init__(self, gains: PDGains = PDGains()):
        self.g = gains

    def __call__(self, state) -> float:
        x, x_dot, theta, theta_dot = map(float, state)

        u = (
            self.g.k_theta * theta
            + self.g.k_theta_dot * theta_dot
            + self.g.k_x * x
            + self.g.k_x_dot * x_dot
        )

        # clamp
        if u > self.g.u_max:
            u = self.g.u_max
        elif u < -self.g.u_max:
            u = -self.g.u_max
        return u