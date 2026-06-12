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

## 🔮 6-DoF Depth-Aware Grasping & Spatial Reasoning

To close the gap between heuristic 2D→3D projection and full 3D spatial reasoning (addressing a core research challenge focus in Tapus's lab), we extended this pipeline with a **real-time depth-aware 6-DoF grasp pose estimator**.

### 1. Depth-Aware Perception Stack
* **Real-time Depth Sensing:** Captures a float depth buffer from the camera.
* **Camera Unprojection:** Utilizes the camera's inverse view-projection matrix to map the 2D segmented pixels into a 3D point cloud of the target object.
* **PCA Orientation Solver:** Computes eigenvectors of the covariance matrix of the 3D point cloud to determine the principal axes of the object.
* **6-DoF Pose Alignment:** Aligns the gripper's approach vector with the object's minor axis (vertical thickness) and finger closing direction with the intermediate axis to minimize collision risk.
* **Midpoint Grasping Height:** Calculates the target grasping height dynamically using the midpoint formula $Z_{mid} = \frac{Z_{table} + Z_{top}}{2}$, preventing finger-table collisions and accommodating arbitrary object heights.

### 2. Benchmarking Results (YCB vs. Primitives)
We evaluated the upgraded 6-DoF pipeline over 10 trials in a headless simulation environment:

| Dataset | Objects | Success Rate | Key Focus |
|---------|---------|--------------|-----------|
| **Primitive Shapes** | Cube, Sphere, Cylinder | **80.0%** | Baseline symmetric shapes |
| **YCB Dataset** | Mustard bottle, Cracker box, Tuna can, Wood block, etc. | **60.0%** | Complex asymmetric meshes |

The results demonstrate that depth-aware 6-DoF point-cloud reasoning enables zero-shot grasping of highly complex, asymmetric YCB geometries without pre-trained CAD models, while highlighting that single-view self-occlusion remains the primary bottleneck for further spatial reasoning improvements.

