"""
record_simulation.py
====================
Runs 3 pick-and-place trials using the fixed VLA pipeline and saves
a GIF + frame images so you can watch the simulation.

Usage:
    python3 record_simulation.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pybullet as p
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from src.environment import RobotPickerEnv
from src.grasp_planner import GraspPlanner

# ── Output paths ──────────────────────────────────────────────────────────────
OUT_DIR = os.path.join("logs", "simulation_frames")
GIF_PATH = os.path.join("logs", "simulation_demo.gif")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Side-view camera for nicer visuals ───────────────────────────────────────
SIDE_W, SIDE_H = 640, 480

def capture_side_view(env) -> np.ndarray:
    """Render a front-angled view of the robot workspace."""
    view = p.computeViewMatrix(
        cameraEyePosition=[1.2, 0.3, 0.9],
        cameraTargetPosition=[0.45, 0.0, 0.45],
        cameraUpVector=[0, 0, 1]
    )
    proj = p.computeProjectionMatrixFOV(
        fov=55, aspect=SIDE_W / SIDE_H, nearVal=0.1, farVal=4.0
    )
    _, _, rgb, _, _ = p.getCameraImage(
        SIDE_W, SIDE_H,
        viewMatrix=view, projectionMatrix=proj,
        renderer=p.ER_TINY_RENDERER
    )
    arr = np.array(rgb).reshape(SIDE_H, SIDE_W, 4)
    return arr[:, :, :3].astype(np.uint8)


def add_overlay(img_arr: np.ndarray, text: str, color=(255, 255, 80)) -> np.ndarray:
    """Burn text label onto frame."""
    img = Image.fromarray(img_arr)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, SIDE_H - 36, SIDE_W, SIDE_H], fill=(20, 20, 20))
    draw.text((12, SIDE_H - 28), text, fill=color)
    return np.array(img)


def record_move(env, target, orn, frames, label, n_captures=8):
    """Execute move and capture n_captures frames during motion."""
    rest = env._get_rest_poses()
    from src.environment import _ARM_FORCES
    ik = p.calculateInverseKinematics(
        env.robot_id, env.end_effector_index,
        target, orn, restPoses=rest,
        maxNumIterations=500, residualThreshold=1e-5
    )
    for i in range(7):
        p.setJointMotorControl2(
            env.robot_id, i, p.POSITION_CONTROL,
            targetPosition=ik[i], force=_ARM_FORCES[i]
        )
    steps_per_capture = 500 // n_captures
    for capture_idx in range(n_captures):
        for _ in range(steps_per_capture):
            p.stepSimulation()
        frame = capture_side_view(env)
        frame = add_overlay(frame, label)
        frames.append(frame)


def main():
    print("Initialising simulation (GUI=False for headless recording)...")
    env = RobotPickerEnv(gui=False)
    planner = GraspPlanner()

    all_frames = []
    TRIALS = 3

    for trial in range(TRIALS):
        print(f"\n── Trial {trial + 1}/{TRIALS} ──────────────────")
        frames = []

        # Spawn YCB objects
        objects = env.spawn_random_objects(num_objects=3, use_ycb=True)
        env.reset_robot()

        # Pick the first object
        obj_name = list(objects.keys())[0]
        obj_id   = objects[obj_name]['id']
        true_pos = np.array(p.getBasePositionAndOrientation(obj_id)[0])

        print(f"  Target: {obj_name} at ({true_pos[0]:.3f}, {true_pos[1]:.3f}, {true_pos[2]:.3f})")

        # Get camera image & depth
        img, depth_img, seg_mask = env.get_camera_image()
        
        # Get bbox of the object from segmentation mask
        mask = (seg_mask & ((1 << 24) - 1)) == obj_id
        y_idx, x_idx = np.where(mask)
        if len(x_idx) == 0:
            print("  ⚠️ Object not visible, skipping")
            continue
        bbox = (int(np.min(x_idx)), int(np.min(y_idx)), int(np.max(x_idx)), int(np.max(y_idx)))

        # Compute 6-DoF grasp
        grasp_pos, grasp_quat = planner.bbox_to_6dof_grasp(
            bbox, depth_img, seg_mask,
            env.view_matrix, env.proj_matrix,
            obj_id
        )

        traj = planner.compute_approach_trajectory_6dof(grasp_pos, grasp_quat)

        # Capture idle state
        for _ in range(4):
            f = capture_side_view(env)
            f = add_overlay(f, f"Trial {trial+1} | Spawned scene | Target: {obj_name}")
            frames.append(f)

        # Move to pre-grasp
        print("  Pre-grasp approach...")
        record_move(env, traj[0][0], traj[0][1], frames,
                    f"Trial {trial+1} | Approaching above {obj_name}")

        # Move to grasp
        print("  Descending to grasp...")
        record_move(env, traj[1][0], traj[1][1], frames,
                    f"Trial {trial+1} | Descending to grasp {obj_name}")

        # Close gripper
        print("  Closing gripper...")
        from src.environment import _GRIP_FORCE
        for j in (9, 10):
            p.setJointMotorControl2(
                env.robot_id, j, p.POSITION_CONTROL,
                targetPosition=0.0, force=_GRIP_FORCE
            )
        for capture_idx in range(6):
            for _ in range(50):
                p.stepSimulation()
            f = capture_side_view(env)
            f = add_overlay(f, f"Trial {trial+1} | Gripping {obj_name}",
                            color=(100, 255, 100))
            frames.append(f)

        # Lift
        print("  Lifting...")
        record_move(env, traj[2][0], traj[2][1], frames,
                    f"Trial {trial+1} | Lifting {obj_name}", n_captures=10)

        # Check success
        final_z = p.getBasePositionAndOrientation(obj_id)[0][2]
        success = final_z > 0.48
        result_text = f"Trial {trial+1} | {'✅ SUCCESS' if success else '❌ FAILED'} | {obj_name} Z={final_z:.3f}"
        print(f"  {result_text}")
        for _ in range(6):
            f = capture_side_view(env)
            f = add_overlay(f, result_text,
                            color=(80, 255, 80) if success else (255, 80, 80))
            frames.append(f)

        all_frames.extend(frames)

    env.close()

    # ── Save frames ───────────────────────────────────────────────────────────
    print(f"\nSaving {len(all_frames)} frames...")
    pil_frames = []
    for i, f in enumerate(all_frames):
        img = Image.fromarray(f)
        img.save(os.path.join(OUT_DIR, f"frame_{i:04d}.png"))
        pil_frames.append(img.resize((640, 480), Image.Resampling.NEAREST))

    # ── Save GIF ──────────────────────────────────────────────────────────────
    print(f"Creating GIF at {GIF_PATH}...")
    pil_frames[0].save(
        GIF_PATH,
        save_all=True,
        append_images=pil_frames[1:],
        loop=0,
        duration=120   # ms per frame → ~8fps
    )
    print(f"\n✅ Done!")
    print(f"   GIF   → {GIF_PATH}")
    print(f"   Frames → {OUT_DIR}/  ({len(all_frames)} frames)")


if __name__ == "__main__":
    main()
