"""PyBullet environment with Franka Panda robot arm and random object scenes."""

import pybullet as p
import pybullet_data
import numpy as np
from typing import List, Dict, Tuple
import random

_ARM_FORCES = [87, 87, 87, 87, 30, 30, 30]
_GRIP_FORCE = 100                              # joints 9-10 (high force for 1kg YCB objects)

_ROBOT_BASE = [-0.1, 0.0, 0.0]

# ── Home configuration ────────────────────────────────────────────────────────
_HOME_JOINTS = [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.785]

GRASP_Z = 0.43


class RobotPickerEnv:
    """Simulated robot picking environment using PyBullet + Franka Panda."""

    def __init__(self, gui: bool = True):
        self.gui = gui

        # ── PyBullet init ─────────────────────────────────────────────────
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        # ── Scene ─────────────────────────────────────────────────────────
        self.plane_id = p.loadURDF("plane.urdf")
        self.table_id = self._create_table()

        # Robot at _ROBOT_BASE — avoids arm-table collision (Bug 1)
        self.robot_id = p.loadURDF(
            "franka_panda/panda.urdf",
            basePosition=_ROBOT_BASE,
            useFixedBase=True
        )

        self.num_joints = p.getNumJoints(self.robot_id)
        self.end_effector_index = 11  # panda_grasptarget_hand

        # Bug 6 fix: set high lateral friction on all robot links (especially
        # the finger links 9 & 10) so the gripper grips instead of pushing.
        for link_idx in range(-1, self.num_joints):
            p.changeDynamics(self.robot_id, link_idx, lateralFriction=100.0)

        # ── Object tracking ───────────────────────────────────────────────
        self.objects: Dict[str, Dict] = {}
        self.object_colors = {
            'red':    [1,   0,   0,   1],
            'blue':   [0,   0,   1,   1],
            'green':  [0,   1,   0,   1],
            'yellow': [1,   1,   0,   1],
            'orange': [1,   0.5, 0,   1],
            'purple': [0.5, 0,   0.5, 1],
        }
        
        # YCB objects mapping names to URDF file paths
        self.ycb_urdfs = {
            'master chef can': 'ycb_assets/002_master_chef_can.urdf',
            'cracker box': 'ycb_assets/003_cracker_box.urdf',
            'sugar box': 'ycb_assets/004_sugar_box.urdf',
            'tomato soup can': 'ycb_assets/005_tomato_soup_can.urdf',
            'mustard bottle': 'ycb_assets/006_mustard_bottle.urdf',
            'tuna fish can': 'ycb_assets/007_tuna_fish_can.urdf',
            'pudding box': 'ycb_assets/008_pudding_box.urdf',
            'gelatin box': 'ycb_assets/009_gelatin_box.urdf',
            'potted meat can': 'ycb_assets/010_potted_meat_can.urdf',
            'banana': 'ycb_assets/011_banana.urdf',
            'bleach cleanser': 'ycb_assets/021_bleach_cleanser.urdf',
            'mug': 'ycb_assets/025_mug.urdf',
            'wood block': 'ycb_assets/036_wood_block.urdf',
            'rubiks cube': 'ycb_assets/077_rubiks_cube.urdf'
        }

        # ── Camera ────────────────────────────────────────────────────────
        self.camera_width  = 640
        self.camera_height = 480
        
        # Fixed camera view and projection matrices
        self.view_matrix = p.computeViewMatrix(
            cameraEyePosition=[0.5, 0, 1.2],
            cameraTargetPosition=[0.5, 0, 0.4],
            cameraUpVector=[0, 1, 0]
        )
        self.proj_matrix = p.computeProjectionMatrixFOV(
            fov=60, aspect=self.camera_width / self.camera_height,
            nearVal=0.1, farVal=3.0
        )

        # ── Prime motors before any sim step (Bug 5) ──────────────────────
        self._set_arm_home()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _create_table(self) -> int:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.5, 0.5, 0.02])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.5, 0.5, 0.02],
                                  rgbaColor=[0.6, 0.4, 0.2, 1])
        return p.createMultiBody(0, col, vis, [0.5, 0, 0.4])

    def _set_arm_home(self):
        """
        Instantly teleport joints to home and activate position-hold motors.
        Must be called before any simulation steps to prevent gravity collapse.
        """
        for i, angle in enumerate(_HOME_JOINTS):
            p.resetJointState(self.robot_id, i, angle)
            p.setJointMotorControl2(
                self.robot_id, i, p.POSITION_CONTROL,
                targetPosition=angle, force=_ARM_FORCES[i]
            )
        # Open gripper
        for j in (9, 10):
            p.resetJointState(self.robot_id, j, 0.04)
            p.setJointMotorControl2(
                self.robot_id, j, p.POSITION_CONTROL,
                targetPosition=0.04, force=_GRIP_FORCE
            )

    def _get_rest_poses(self) -> List[float]:
        """Current joint angles for use as IK rest poses (7 arm + 2 fingers)."""
        rest = [p.getJointState(self.robot_id, i)[0] for i in range(7)]
        rest += [p.getJointState(self.robot_id, j)[0] for j in (9, 10)]
        return rest

    @staticmethod
    def _down_orn():
        """Quaternion: end-effector pointing straight down (-Z world)."""
        return p.getQuaternionFromEuler([np.pi, 0, 0])

    # ── Public API ────────────────────────────────────────────────────────────

    def spawn_random_objects(self, num_objects: int = 5, use_ycb: bool = False) -> Dict[str, Dict]:
        """Spawn random coloured primitive objects or YCB objects on the table and let them settle."""
        for meta in self.objects.values():
            p.removeBody(meta['id'])
        self.objects.clear()

        if use_ycb:
            available_names = list(self.ycb_urdfs.keys())
            random.shuffle(available_names)
            selected_names = available_names[:num_objects]

            for i, name in enumerate(selected_names):
                urdf_path = self.ycb_urdfs[name]
                # Keep objects in reachable area
                x = random.uniform(0.35, 0.58)
                y = random.uniform(-0.18, 0.18)
                z = 0.45

                # Random rotation to make 6-DoF planning challenging and realistic
                yaw = random.uniform(-np.pi, np.pi)
                pitch = random.uniform(-np.pi/15, np.pi/15) # minor tilt
                roll = random.uniform(-np.pi/15, np.pi/15)
                orn = p.getQuaternionFromEuler([roll, pitch, yaw])

                # Load the object in the environment (globalScaling=0.06 matches standard object sizes)
                obj_id = p.loadURDF(
                    urdf_path,
                    basePosition=[x, y, z],
                    baseOrientation=orn,
                    useFixedBase=False,
                    globalScaling=0.06
                )

                # High friction so gripper can hold the complex shapes securely
                p.changeDynamics(obj_id, -1,
                                 lateralFriction=100.0,
                                 rollingFriction=0.1,
                                 spinningFriction=0.1)

                self.objects[name] = {
                    'id': obj_id,
                    'name': name,
                    'color': 'ycb', # YCB objects have natural colors
                    'shape': name,
                    'position': [x, y, z]
                }
        else:
            shapes = ['cube', 'sphere', 'cylinder']
            colors = list(self.object_colors.keys())
            random.shuffle(colors)

            for i in range(num_objects):
                shape = random.choice(shapes)
                color_name = colors[i % len(colors)]
                color = self.object_colors[color_name]
                x = random.uniform(0.30, 0.58)   # verified reachable X range
                y = random.uniform(-0.20, 0.20)  # verified reachable Y range

                if shape == 'cube':
                    sz = random.uniform(0.03, 0.05)
                    col_s = p.createCollisionShape(p.GEOM_BOX, halfExtents=[sz]*3)
                    vis_s = p.createVisualShape(p.GEOM_BOX, halfExtents=[sz]*3,
                                                rgbaColor=color)
                    name = f"{color_name}_cube"
                elif shape == 'sphere':
                    r = random.uniform(0.03, 0.05)
                    col_s = p.createCollisionShape(p.GEOM_SPHERE, radius=r)
                    vis_s = p.createVisualShape(p.GEOM_SPHERE, radius=r,
                                                rgbaColor=color)
                    name = f"{color_name}_sphere"
                else:
                    r = random.uniform(0.03, 0.04)
                    h = random.uniform(0.06, 0.10)
                    col_s = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=h)
                    vis_s = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=h,
                                                rgbaColor=color)
                    name = f"{color_name}_cylinder"

                obj_id = p.createMultiBody(0.2, col_s, vis_s, [x, y, 0.45])
                # High friction so gripper can hold all shape types (Bug 6)
                p.changeDynamics(obj_id, -1,
                                 lateralFriction=100.0,
                                 rollingFriction=0.1,
                                 spinningFriction=0.1)
                self.objects[name] = {
                    'id': obj_id, 'color': color_name,
                    'shape': shape, 'position': [x, y, 0.45]
                }

        # Settle objects — arm motors are already active so arm won't drift
        for _ in range(200):
            p.stepSimulation()

        return self.objects

    def get_camera_image(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Capture top-down RGB image, depth image, and segmentation mask (640×480)."""
        _, _, rgb, depth, seg = p.getCameraImage(
            self.camera_width, self.camera_height,
            viewMatrix=self.view_matrix, projectionMatrix=self.proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        arr = np.array(rgb).reshape(self.camera_height, self.camera_width, 4)
        depth_arr = np.array(depth).reshape(self.camera_height, self.camera_width)
        seg_arr = np.array(seg).reshape(self.camera_height, self.camera_width)
        return arr[:, :, :3], depth_arr, seg_arr

    def move_to_position(self, target_pos: List[float],
                         target_orn: List[float] = None,
                         steps: int = 500) -> bool:
        """
        Move the end-effector to *target_pos* using IK + position control.

        Returns True if the EE reached within 5 cm of the target.
        """
        if target_orn is None:
            target_orn = self._down_orn()

        rest = self._get_rest_poses()
        joint_poses = p.calculateInverseKinematics(
            self.robot_id, self.end_effector_index,
            target_pos, target_orn,
            restPoses=rest,
            maxNumIterations=500, residualThreshold=1e-5
        )

        for i in range(7):
            p.setJointMotorControl2(
                self.robot_id, i, p.POSITION_CONTROL,
                targetPosition=joint_poses[i],
                force=_ARM_FORCES[i]
            )

        for _ in range(steps):
            p.stepSimulation()
            if self.gui:
                import time
                time.sleep(1. / 240.)

        ee = np.array(p.getLinkState(self.robot_id, self.end_effector_index)[0])
        return bool(np.linalg.norm(ee - np.array(target_pos)) < 0.05)

    def grasp(self, steps: int = 300):
        """Close the gripper fingers."""
        for j in (9, 10):
            p.setJointMotorControl2(
                self.robot_id, j, p.POSITION_CONTROL,
                targetPosition=0.0, force=_GRIP_FORCE
            )
        for _ in range(steps):
            p.stepSimulation()

    def release(self, steps: int = 150):
        """Open the gripper fingers."""
        for j in (9, 10):
            p.setJointMotorControl2(
                self.robot_id, j, p.POSITION_CONTROL,
                targetPosition=0.04, force=_GRIP_FORCE
            )
        for _ in range(steps):
            p.stepSimulation()

    def reset_robot(self):
        """Teleport the arm to home and hold it there."""
        self._set_arm_home()
        for _ in range(150):
            p.stepSimulation()

    def close(self):
        """Shutdown simulation."""
        p.disconnect()
