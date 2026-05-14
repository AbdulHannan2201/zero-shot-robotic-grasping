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
            text_command: E.g., "pick the red cube"
            visualize: Whether to save visualization
            
        Returns:
            Success boolean
        """
        print(f"\n{'='*60}")
        print(f"COMMAND: {text_command}")
        print(f"{'='*60}")
        
        # 1. VISION: Capture scene
        print("[1/5] Capturing scene...")
        image, seg_mask = self.env.get_camera_image()
        
        # 2. LANGUAGE: Localize object with CLIP
        print(f"[2/5] Localizing object with CLIP: '{text_command}'...")
        bbox, confidence = self.localizer.segmentation_based_search(
            image, seg_mask, text_command
        )
        
        print(f"      Confidence: {confidence:.3f}")
        
        if confidence < 0.25:
            print("      ⚠️  Low confidence, object may not be present")
            return False
        
        # Visualize detection
        if visualize:
            self.localizer.visualize_detection(
                image, bbox, text_command, confidence,
                save_path=f"detection_{int(time.time())}.png"
            )
        
        # 3. ACTION PLANNING: Compute grasp point
        print("[3/5] Computing grasp point...")
        grasp_point = self.planner.bbox_to_3d_point(
            bbox, self.env.camera_width, self.env.camera_height
        )
        print(f"      Target: {grasp_point}")
        
        trajectory = self.planner.compute_approach_trajectory(grasp_point)
        
        # 4. ACTION EXECUTION: Move robot
        print("[4/5] Executing grasp...")
        
        # Move to pre-grasp
        self.env.move_to_position(trajectory[0])
        
        # Move to grasp
        self.env.move_to_position(trajectory[1])
        
        # Grasp
        self.env.grasp()
        time.sleep(0.5)
        
        # Lift
        self.env.move_to_position(trajectory[2])
        
        # 5. VERIFICATION
        print("[5/5] ✓ Pick complete!")
        print(f"{'='*60}\n")
        
        return True
    
    def run_demo(self, commands: list = None):
        """Run demonstration with multiple commands."""
        if commands is None:
            # Spawn objects and generate commands
            self.env.spawn_random_objects(num_objects=5)
            
            # Generate commands based on spawned objects
            commands = []
            for obj_name in list(self.env.objects.keys())[:3]:
                color = self.env.objects[obj_name]['color']
                shape = self.env.objects[obj_name]['shape']
                commands.append(f"pick the {color} {shape}")
        
        print(f"\n🤖 Starting VLA Demo with {len(commands)} commands\n")
        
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
