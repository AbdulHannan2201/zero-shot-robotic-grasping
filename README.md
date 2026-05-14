# Zero-Shot Robotic Grasping

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://python.org)
[![PyBullet](https://img.shields.io/badge/PyBullet-Physics-red)](https://pybullet.org)
[![CLIP](https://img.shields.io/badge/OpenAI-CLIP-green)](https://github.com/openai/CLIP)

A modular pipeline for autonomous robotic manipulation, combining **OpenAI's CLIP** for zero-shot visual grounding and **PyBullet** for kinematic simulation. Given a natural language command (e.g., *"pick the red cube"*), the system segments the environment, localizes the target object semantically, plans a grasp trajectory, and executes it using Inverse Kinematics on a simulated Franka Panda robot arm.

![VLA Simulation Demo](logs/simulation_demo.gif)

## 🌟 Key Features

* **Zero-Shot Object Localization:** Uses OpenAI's `ViT-B/32` CLIP model to map free-form text commands to visual objects without any fine-tuning.
* **Robust Grasp Planning:** Computes a full 3D grasping approach and retreat trajectory with precise bounding box to world-coordinate transformations.
* **Physics Simulation:** Fully simulated environment in PyBullet, featuring real-world friction mechanics and joint force limitations for realistic movement.
* **Modular Architecture:** Cleanly separated perception (`vision_language.py`), planning (`grasp_planner.py`), and execution (`environment.py`) layers.

## 📂 Project Structure

```text
.
├── logs/                   # Generated recordings and images
├── scripts/                # Execution scripts
│   ├── auto_demo.py        # Endless GUI loop of random spawns & commands
│   ├── demo_interactive.py # Terminal-based interactive picking session
│   ├── evaluate.py         # Headless evaluation script over N trials
│   └── record_simulation.py# Headless simulation generating GIFs
└── src/                    # Core VLA Pipeline
    ├── environment.py      # PyBullet scene and Franka Panda integration
    ├── grasp_planner.py    # 2D BBox to 3D trajectory calculation
    ├── pipeline.py         # End-to-end wrapper (Perceive -> Plan -> Act)
    └── vision_language.py  # CLIP integration and bounding box scoring
```

## 🚀 Quick Start

**1. Install Dependencies**
```bash
pip install -r requirements.txt
```

**2. Run the Interactive Demo**
Provides a live PyBullet GUI where you can manually type commands like `"pick the green sphere"`.
```bash
python scripts/demo_interactive.py
```

**3. Run the Autonomous Demo**
A completely hands-off visual demonstration of the robot spawning, reasoning, and grasping randomly.
```bash
python scripts/auto_demo.py
```

**4. Record Headless Simulation**
Run a batch of simulated trials without a GUI and generate a `.gif` showcasing the results in `logs/`.
```bash
python scripts/record_simulation.py
```

## 🧠 How It Works

1. **Scene Setup:** Random primitive objects (spheres, cubes, cylinders) of various colors are spawned on a simulated table.
2. **Visual Processing:** An RGB camera captures a top-down view, and PyBullet generates an instance segmentation mask.
3. **Semantic Grounding:** Bounding boxes are extracted from the masks. Each image patch is encoded via CLIP and matched against the CLIP embedding of the text command.
4. **Trajectory Generation:** The highest-scoring bounding box is mapped back to 3D workspace coordinates. A 3-step trajectory (pre-grasp, grasp, lift) is computed.
5. **Execution:** The Franka Panda arm navigates the trajectory using PyBullet's Inverse Kinematics solver, carefully managing gripper friction and joint limits to secure the payload.
