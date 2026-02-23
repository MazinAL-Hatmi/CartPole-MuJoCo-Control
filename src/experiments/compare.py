import numpy as np

from src.metrics import compute_metrics


def load_log(path: str):
    d = np.load(path)
    states = d["states"]
    u = d["controls"]
    dt = float(d["dt"])
    return states, u, dt


def main():
    pd_states, pd_u, _ = load_log("pd_log.npz")
    lqr_states, lqr_u, _ = load_log("lqr_log.npz")

    pd_m = compute_metrics(pd_states, pd_u)
    lqr_m = compute_metrics(lqr_states, lqr_u)

    keys = list(pd_m.keys())

    print("=== PD vs LQR (metrics) ===")
    print(f"{'metric':26s} | {'PD':>12s} | {'LQR':>12s}")
    print("-" * 56)
    for k in keys:
        print(f"{k:26s} | {pd_m[k]:12.6f} | {lqr_m[k]:12.6f}")


if __name__ == "__main__":
    main()