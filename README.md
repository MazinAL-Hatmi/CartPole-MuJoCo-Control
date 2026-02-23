# Inverted Pendulum (Cart-Pole) Control using MuJoCo  
**Robot Programming Course – Fall 2025**

## 📖 Project Overview
This project implements and compares two classical control strategies for stabilizing an inverted pendulum (cart-pole system):
- **PD (Proportional-Derivative) Controller**
- **LQR (Linear Quadratic Regulator)**

The system is simulated using **MuJoCo**, and performance is evaluated using quantitative metrics and robustness testing under external disturbances.

## 🎯 Goal and Objectives
### Goal
Stabilize the inverted pendulum in the upright position and compare controller performance.

### Objectives
- Model the cart-pole system in MuJoCo
- Implement PD and LQR controllers
- Compare stability, cart drift, and control effort
- Perform robustness testing using an external push disturbance
- Visualize and log results (plots + saved logs)

## 🛠 Technologies Used
- Python 3.11
- MuJoCo 3.x
- NumPy
- SciPy (Discrete LQR / Riccati equation)
- Matplotlib (plots)

## 🧠 System Description
The system consists of:
- A cart moving along the x-axis (1 DOF)
- A pole attached via a hinge joint (1 DOF)

State vector:
\[
x = [x, \dot{x}, \theta, \dot{\theta}]
\]
Where:
- `x` = cart position
- `θ` = pole angle (0 = upright)

Control input:
- Horizontal force applied to the cart

## 🎮 Controllers
### 1️⃣ PD Controller
Control law (with cart-centering terms):
\[
u = k_\theta \theta + k_{\dot{\theta}} \dot{\theta} + k_x x + k_{\dot{x}} \dot{x}
\]

Advantages:
- Simple and fast
- Easy manual tuning

Limitations:
- Requires gain tuning
- Can reach actuator saturation under strong disturbances

### 2️⃣ LQR Controller
Discrete-time LQR controller minimizing:
\[
J = \sum (x^T Q x + u^T R u)
\]

Implementation details:
- Linearization around upright equilibrium using **finite differences** in MuJoCo
- Solve **discrete-time** Riccati equation
- Compute optimal gain \(K\)

Control law:
\[
u = -Kx
\]

Advantages:
- Systematic design (Q/R tuning)
- Typically lower control effort and reduced cart drift

## 📊 Experiments
### 1️⃣ Stabilization Test
Initial condition:
- Small initial pole angle (0.25 rad)

Metrics:
- θ RMSE (rad)
- max |x| (m)
- max |u|
- control effort (∑u²)

### 2️⃣ Robustness Test (External Push)
Disturbance:
- 15 N horizontal force
- Duration: 0.15 s
- Applied at t = 10 s
- Total simulation time: 20 s

Evaluation:
- Recovery behavior after disturbance
- Control saturation
- Peak deviations

## 📈 Results Summary
### Without Push
- LQR achieved lower control effort
- LQR reduced cart displacement
- PD showed slightly smaller angle RMSE in some runs

### With Push (15N disturbance)
- Both controllers maintained stability
- PD reached actuator saturation (max |u| hit the limit)
- LQR stayed below saturation more often
- Plots show system response around the disturbance time

Saved plots:
- `plot_x.png` (cart position)
- `plot_theta.png` (pole angle)
- `plot_u.png` (control input)

## 🧩 Software Architecture
```text
Cart_Pole/
├── src/
│   ├── __init__.py
│   ├── main.py
│   ├── metrics.py
│   ├── view_cartpole.py
│   ├── control/
│   │   ├── __init__.py
│   │   ├── pd.py
│   │   └── lqr.py
│   ├── sim/
│   │   ├── __init__.py
│   │   ├── env.py
│   │   └── models/
│   ├── experiments/
│   │   ├── __init__.py
│   │   ├── run_pd.py
│   │   ├── run_lqr.py
│   │   ├── compare.py
│   │   ├── push_test.py
│   │   └── plot_logs.py
│   └── results/
│       ├── logs/
│       └── plots/
├── requirements.txt
├── README.md
└── .gitignore

Design principles applied:

SOLID (Single Responsibility per module)

DRY, KISS

Strategy pattern: PD and LQR controllers share the same callable interface and are interchangeable in experiments.

🚀 Installation & Launch
1️⃣ Install dependencies
pip install -r requirements.txt
2️⃣ Run PD controller
python -m src.experiments.run_pd
3️⃣ Run LQR controller
python -m src.experiments.run_lqr
4️⃣ Compare metrics
python -m src.experiments.compare
5️⃣ Run robustness push test
python -m src.experiments.push_test
6️⃣ Plot results
python -m src.experiments.plot_logs
📚 Future Improvements

Implement swing-up controller (recover from downward position)

Add MPC controller

Add automatic gain tuning

Extend to 2-link inverted pendulum

👤 Author

Student: Mazin Mohamed Hamdan Al-Hatmi
Course: Robot Programming – Fall 2025
University: ITMO
ISU-ID: 508940