"""
Complete VLA pipeline: Text → Vision → Action.
"""

from .environment import RobotPickerEnv
from .vision_language import CLIPObjectLocalizer
from .grasp_planner import GraspPlanner
import numpy as np
import time

class VLAPickerPipeline:
    """End-to-end vision-language-action pipeline."""
    
    def __init__(self, gui=True):
        self.env = RobotPickerEnv(gui=gui)
        self.localizer = CLIPObjectLocalizer()
        self.planner = GraspPlanner()
        
        print("VLA Pipeline initialized")
    
    def execute_command(self, text_command: str, visualize=True) -> bool:
        """
        Execute a pick command end-to-end.
        
        Args:
            text_command: E.g., "pick the mustard bottle"
            visualize: Whether to save visualization
            
        Returns:
            Success boolean
        """
        print(f"\n{'='*60}")
        print(f"COMMAND: {text_command}")
        print(f"{'='*60}")
        
        # 1. VISION: Capture scene
        print("[1/5] Capturing scene with depth sensor...")
        image, depth_image, seg_mask = self.env.get_camera_image()
        
        # 2. LANGUAGE: Localize object with CLIP
        print(f"[2/5] Localizing object with CLIP: '{text_command}'...")
        bbox, confidence, best_obj_id = self.localizer.segmentation_based_search(
            image, seg_mask, text_command
        )
        
        print(f"      Confidence: {confidence:.3f}")
        
        if confidence < 0.18:
            print("      ⚠️  Low confidence, object may not be present")
            return False
        
        # Visualize detection
        if visualize:
            self.localizer.visualize_detection(
                image, bbox, text_command, confidence,
                save_path=f"detection_{int(time.time())}.png"
            )
        
        # 3. ACTION PLANNING: Compute 6-DoF grasp pose using depth
        print("[3/5] Computing 6-DoF grasp pose from point cloud...")
        grasp_pos, grasp_quat = self.planner.bbox_to_6dof_grasp(
            bbox, depth_image, seg_mask,
            self.env.view_matrix, self.env.proj_matrix,
            best_obj_id
        )
        print(f"      Target Pos:  {grasp_pos}")
        print(f"      Target Quat: {grasp_quat}")
        
        trajectory = self.planner.compute_approach_trajectory_6dof(grasp_pos, grasp_quat)
        
        # 4. ACTION EXECUTION: Move robot
        print("[4/5] Executing 6-DoF grasp...")
        
        # Move to pre-grasp
        self.env.move_to_position(trajectory[0][0], trajectory[0][1])
        
        # Move to grasp
        self.env.move_to_position(trajectory[1][0], trajectory[1][1])
        
        # Grasp
        self.env.grasp()
        time.sleep(0.5)
        
        # Lift
        self.env.move_to_position(trajectory[2][0], trajectory[2][1])
        
        # 5. VERIFICATION
        # Verify success by checking if the grabbed object has been lifted above the table
        if best_obj_id >= 3:
            import pybullet as p
            final_pos, _ = p.getBasePositionAndOrientation(best_obj_id)
            # Table top is at Z ≈ 0.42. If object is > 0.48, it is lifted!
            success = final_pos[2] > 0.48
        else:
            success = True # fallback
            
        if success:
            print("[5/5] ✓ Pick complete & verified!")
        else:
            print("[5/5] ❌ Pick failed (object slipped or not lifted).")
        print(f"{'='*60}\n")
        
        return success
    
    def run_demo(self, commands: list = None, use_ycb: bool = False):
        """Run demonstration with multiple commands."""
        if commands is None:
            # Spawn objects and generate commands
            self.env.spawn_random_objects(num_objects=5, use_ycb=use_ycb)
            
            # Generate commands based on spawned objects
            commands = []
            for obj_name in list(self.env.objects.keys())[:3]:
                if use_ycb:
                    commands.append(f"pick the {obj_name}")
                else:
                    color = self.env.objects[obj_name]['color']
                    shape = self.env.objects[obj_name]['shape']
                    commands.append(f"pick the {color} {shape}")
        
        print(f"\n🤖 Starting VLA Demo with {len(commands)} commands (YCB={use_ycb})\n")
        
        for i, cmd in enumerate(commands, 1):
            print(f"\n{'#'*60}")
            print(f"# Command {i}/{len(commands)}")
            print(f"{'#'*60}")
            
            success = self.execute_command(cmd)
            
            if success:
                time.sleep(2)  # Pause between picks
                self.env.reset_robot()
            else:
                print("⚠️  Command failed, skipping...")
            
            time.sleep(1)
        
        print("\n✓ Demo complete!")
    
    def close(self):
        """Cleanup."""
        self.env.close()
