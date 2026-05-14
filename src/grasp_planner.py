"""
Grasp point computation from 2D bounding boxes.

Camera geometry (must match RobotPickerEnv):
  - Position : (0.5, 0, 1.2)  looking at (0.5, 0, 0.4)
  - Vertical FOV : 60°
  - Image size   : 640 × 480
"""

import numpy as np
from typing import Tuple, List

# ── Camera constants (match RobotPickerEnv.get_camera_image) ─────────────────
_CAM_X   = 0.5    # camera & table-centre X offset
_CAM_Z   = 1.2    # camera height (m)
_TABLE_Z = 0.4    # table surface height (m)
_FOV_DEG = 60.0   # vertical field of view (degrees)

# ── Grasp height (must match GRASP_Z in environment.py) ──────────────────────
# Link 11 (grasptarget_hand) is 0.0266 m above the fingertip collision mesh.
# Objects rest at Z ≈ 0.45. So EE should target Z = 0.45 - 0.0266 ≈ 0.43 m.
_GRASP_Z = 0.43


class GraspPlanner:
    """Converts CLIP-detected 2D bounding boxes into 3D grasp waypoints."""

    def bbox_to_3d_point(
        self,
        bbox: Tuple[int, int, int, int],
        image_width:  int,
        image_height: int,
        grasp_z: float = _GRASP_Z,
    ) -> List[float]:
        """
        Unproject a 2D bounding-box centre to a 3D world grasp point.

        The camera sits at (_CAM_X, 0, _CAM_Z) looking straight down.
        PyBullet's computeProjectionMatrixFOV uses *vertical* FOV; the
        horizontal FOV is derived from the image aspect ratio.

        Pixel convention:
          image-right (+col) → world +X
          image-down  (+row) → world -Y   (PyBullet Y points "forward")

        Args:
            bbox        : (x1, y1, x2, y2) pixel bounding box.
            image_width : rendered image width in pixels.
            image_height: rendered image height in pixels.
            grasp_z     : desired EE Z for the grasptarget link (default 0.43 m).

        Returns:
            [world_x, world_y, grasp_z]
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5

        # Normalise pixel centre to [-1, +1]
        nx = (cx / image_width)  * 2.0 - 1.0
        ny = (cy / image_height) * 2.0 - 1.0

        # Camera-to-table distance
        cam_dist = _CAM_Z - _TABLE_Z                      # 0.8 m

        # Half-extents of the visible scene on the table plane
        fov_rad  = np.radians(_FOV_DEG)
        half_h   = cam_dist * np.tan(fov_rad * 0.5)       # vertical
        half_w   = half_h * (image_width / image_height)  # horizontal

        world_x =  _CAM_X + nx * half_w   # image-right  → world +X
        world_y = -ny * half_h            # image-down   → world -Y

        return [world_x, world_y, grasp_z]

    def compute_approach_trajectory(
        self,
        grasp_point: List[float],
        pre_grasp_offset: float = 0.15,
        lift_offset: float = 0.30,
    ) -> List[List[float]]:
        """
        Build a 3-waypoint pick trajectory.

        Returns:
            [pre_grasp, grasp, lift]  — each is [x, y, z].
        """
        x, y, z = grasp_point
        return [
            [x, y, z + pre_grasp_offset],  # 1. approach from above
            [x, y, z],                      # 2. grasp
            [x, y, z + lift_offset],        # 3. lift
        ]
