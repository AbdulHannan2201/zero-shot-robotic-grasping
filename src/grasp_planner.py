"""
Grasp point computation from 2D bounding boxes.

Camera geometry (must match RobotPickerEnv):
  - Position : (0.5, 0, 1.2)  looking at (0.5, 0, 0.4)
  - Vertical FOV : 60°
  - Image size   : 640 × 480
"""

import numpy as np
from typing import Tuple, List
import pybullet as p
from scipy.spatial.transform import Rotation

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
    """Converts CLIP-detected 2D bounding boxes into 3D/6-DoF grasp waypoints."""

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

    def bbox_to_6dof_grasp(
        self,
        bbox: Tuple[int, int, int, int],
        depth_img: np.ndarray,
        seg_mask: np.ndarray,
        view_matrix: List[float],
        proj_matrix: List[float],
        target_obj_id: int,
    ) -> Tuple[List[float], List[float]]:
        """
        Compute a 6-DoF grasp pose (3D position and 3D orientation quaternion)
        using depth sensor point cloud and PCA on the segmented object.
        """
        H, W = depth_img.shape

        # 1. Get inverse view-projection matrix
        V = np.array(view_matrix).reshape(4, 4).T
        P = np.array(proj_matrix).reshape(4, 4).T
        inv_VP = np.linalg.inv(P @ V)

        # 2. Get target object mask
        mask = (seg_mask & ((1 << 24) - 1)) == target_obj_id
        y_indices, x_indices = np.where(mask)

        if len(x_indices) == 0:
            # Fallback to standard top-down grasp at bbox center
            print("      ⚠️ Target object mask empty, falling back to heuristic top-down grasp")
            grasp_pos = self.bbox_to_3d_point(bbox, W, H)
            grasp_quat = p.getQuaternionFromEuler([np.pi, 0, 0])
            return grasp_pos, list(grasp_quat)

        # 3. Unproject pixels belonging to the target object to 3D world coordinates
        ndc_x = (x_indices / W) * 2.0 - 1.0
        ndc_y = 1.0 - (y_indices / H) * 2.0
        ndc_z = depth_img[y_indices, x_indices] * 2.0 - 1.0

        # Homogeneous NDC coordinates
        ndc_pts = np.stack([ndc_x, ndc_y, ndc_z, np.ones_like(ndc_z)], axis=-1)

        # Transform to world coordinates
        world_pts = ndc_pts @ inv_VP.T
        world_pts = world_pts[:, :3] / world_pts[:, 3:4]

        # Filter out table points (keeping points higher than table surface + margin)
        valid_mask = world_pts[:, 2] > 0.422
        if np.sum(valid_mask) > 10:
            world_pts = world_pts[valid_mask]

        # Compute centroid
        centroid = np.mean(world_pts, axis=0)

        # 4. Perform PCA to find principal axes
        covariance_matrix = np.cov(world_pts.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

        # Sort eigenvectors by eigenvalues in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        v1 = eigenvectors[:, 0] # Major axis
        v2 = eigenvectors[:, 1] # Intermediate axis
        v3 = eigenvectors[:, 2] # Minor axis

        # 5. Formulate the 6-DoF grasp orientation
        # Check if the object is standing vertically (major axis v1 is aligned with Z)
        is_standing = abs(v1[2]) > 0.707

        if is_standing:
            # For standing objects, approach straight down to avoid hitting the top/sides
            z_g = np.array([0.0, 0.0, -1.0])
            
            # Align gripper fingers to close along the horizontal projection of the thinnest axis (v3)
            x_g = v3.copy()
            x_g[2] = 0.0 # project to horizontal plane
            x_g_norm = np.linalg.norm(x_g)
            if x_g_norm > 1e-4:
                x_g = x_g / x_g_norm
            else:
                # Fallback to v2 projection if v3 is vertical
                x_g = v2.copy()
                x_g[2] = 0.0
                x_g = x_g / np.linalg.norm(x_g)
                
            # Compute gripper Y-axis
            y_g = np.cross(z_g, x_g)
            y_g = y_g / np.linalg.norm(y_g)
        else:
            # For lying objects, allow 6-DoF tilt based on the object's 3D orientation
            z_g = v3.copy()
            if z_g[2] > 0:
                z_g = -z_g

            # Clip tilt angle relative to -Z axis to a maximum of 25 degrees for table clearance
            max_tilt = np.radians(25.0)
            cos_tilt = -z_g[2]
            if cos_tilt < np.cos(max_tilt):
                xy_norm = np.linalg.norm(z_g[:2])
                if xy_norm > 0:
                    z_g[:2] = (z_g[:2] / xy_norm) * np.sin(max_tilt)
                    z_g[2] = -np.cos(max_tilt)
            z_g = z_g / np.linalg.norm(z_g)

            # Gripper Y-axis aligns with major axis v1 (projected onto plane perpendicular to z_g)
            y_g = v1 - np.dot(v1, z_g) * z_g
            y_g = y_g / np.linalg.norm(y_g)

            # Gripper X-axis (fingers closing direction) is the cross product
            x_g = np.cross(y_g, z_g)
            x_g = x_g / np.linalg.norm(x_g)

        # Construct rotation matrix and convert to quaternion
        R_matrix = np.stack([x_g, y_g, z_g], axis=1)
        quat = Rotation.from_matrix(R_matrix).as_quat()

        # 6. Grasp position: calculate midpoint between table surface (Z=0.42) and top surface (centroid[2])
        # Pybullet's panda_grasptarget_hand (link 11) is 0.0266m above fingertips.
        # This midpoint adapts perfectly to any height: tall mustard bottle or thin gelatin box.
        z_mid = max(0.426, (0.42 + centroid[2]) / 2.0)
        grasp_z = z_mid + 0.0266

        grasp_pos = [centroid[0], centroid[1], grasp_z]

        return grasp_pos, list(quat)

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

    def compute_approach_trajectory_6dof(
        self,
        grasp_point: List[float],
        grasp_quat: List[float],
        pre_grasp_offset: float = 0.12,
        lift_offset: float = 0.25,
    ) -> List[Tuple[List[float], List[float]]]:
        """
        Build a 3-waypoint 6-DoF pick trajectory.
        Each waypoint is a Tuple of (position, orientation).
        """
        # Convert quaternion to rotation matrix to compute pre-grasp position along the approach axis
        R_mat = Rotation.from_quat(grasp_quat).as_matrix()
        # The Z-axis of the gripper (3rd column of R_mat) is the approach direction.
        # So we back off along the gripper's Z-axis (negative Z-axis of gripper) for pre-grasp
        z_axis = R_mat[:, 2]

        pre_grasp_pos = np.array(grasp_point) - z_axis * pre_grasp_offset
        # Lift goes straight up for safety
        lift_pos_up = np.array(grasp_point) + np.array([0, 0, lift_offset])

        return [
            (list(pre_grasp_pos), grasp_quat),
            (grasp_point, grasp_quat),
            (list(lift_pos_up), grasp_quat)
        ]
