# Real-Time Spatiotemporal PINNs for Smart Actuator Control

![PINN Results](assets/MDPI_Figure_PINN_Results.png)

## Overview
This repository contains a reference implementation of a **Spatiotemporal Physics-Informed Neural Network (ST-PINN)** designed for the closed-loop control of compliant mechatronic systems (e.g., smart material actuators). 

Unlike standard "black-box" neural networks, this architecture embeds thermodynamic and mechanical constraints directly into the loss function, ensuring physical consistency while modeling rate-dependent hysteresis.

**Read the full Technical Whitepaper [here](docs/ST-PINN-Whitepaper.pdf).**

## Hardware Optimization & "Self-Hosted Lab"
A major bottleneck in Machine Learning-based Model Predictive Control (MPC) is the computational latency of the surrogate model. To achieve the high-frequency inference required for real-time mechatronics, this environment was custom-built to utilize next-generation hardware:
* **Hardware:** NVIDIA GeForce RTX 5070 (Blackwell Architecture, `sm_120`)
* **Compilation:** PyTorch 2.12.0.dev (Nightly) utilizing the **Triton Compiler** for Just-In-Time (JIT) kernel generation.
* **Result:** Successfully bypasses standard Python execution overhead, fully saturating the Blackwell Tensor Cores for high-speed sequence modeling.

## Key Technical Features
- **Truncated Backpropagation Through Time (TBPTT):** Memory-efficient sequence training preventing computational graph bloat during continuous time-series learning.
- **Physics-Informed Loss:** Integrates a proportional physical constraint penalty alongside standard MSE to enforce mechanical boundaries.
- **Hardware-in-the-Loop Readiness:** Designed to be lightweight enough to drop into existing ROS2 or PyBullet control environments.

## Quick Start
```bash
# Clone the repository
git clone [https://github.com/yourusername/ST-PINN-Mechatronics-Control.git](https://github.com/yourusername/ST-PINN-Mechatronics-Control.git)
cd ST-PINN-Mechatronics-Control

# Install dependencies
pip install -r requirements.txt

# 1. Run the training pipeline and generate inference plots
python scripts/train_and_visualize.py

# 2. Run the hardware benchmark to test inference latency
python scripts/benchmark_hardware.py
