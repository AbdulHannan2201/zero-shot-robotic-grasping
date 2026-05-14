"""
Autonomous PyBullet OpenGL Demonstration

Runs the PyBullet GUI natively and automatically executes the VLA pipeline
by randomly picking objects in an endless loop.
"""

import time
import random
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pipeline import VLAPickerPipeline
import pybullet as p

def run_auto_demo():
    print("Initializing PyBullet in OpenGL mode...")
    # Initialize with gui=True to open the native PyBullet window
    pipeline = VLAPickerPipeline(gui=True)
    
    # Configure PyBullet camera to a nice viewing angle
    p.resetDebugVisualizerCamera(
        cameraDistance=1.2,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0.45, 0.0, 0.45]
    )

    print("\n" + "="*50)
    print("VLA Autonomous Demo Started")
    print("Watch the PyBullet window!")
    print("="*50 + "\n")

    try:
        while True:
            print("\nSpawning new objects...")
            objects = pipeline.env.spawn_random_objects(num_objects=3)
            pipeline.env.reset_robot()
            
            # Let them settle visually
            for _ in range(100):
                p.stepSimulation()
                time.sleep(1/240.0)
            
            # Pick a random object to command
            target_obj = random.choice(list(objects.values()))
            color = target_obj['color']
            shape = target_obj['shape']
            command = f"pick the {color} {shape}"
            
            print(f"\n[AUTO-COMMAND] Executing: '{command}'")
            time.sleep(1)  # Brief pause for viewer
            
            # Execute the command visually
            success = pipeline.execute_command(command, visualize=False)
            
            if success:
                print(f"✅ Successfully picked {color} {shape}!")
            else:
                print(f"❌ Failed to pick {color} {shape}.")
                
            # Keep holding the object for a second
            for _ in range(100):
                p.stepSimulation()
                time.sleep(1/240.0)
                
    except KeyboardInterrupt:
        print("\nDemo stopped by user.")
    finally:
        pipeline.close()

if __name__ == "__main__":
    run_auto_demo()
