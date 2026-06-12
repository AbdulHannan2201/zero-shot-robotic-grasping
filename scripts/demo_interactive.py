"""
Interactive demo: type commands and watch the robot execute.
"""

import sys
import os
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import VLAPickerPipeline

def main():
    parser = argparse.ArgumentParser(description="Run interactive VLA demo.")
    parser.add_argument("--ycb", action="store_true", help="Spawn YCB objects instead of primitive shapes.")
    args = parser.parse_args()

    # Initialize pipeline
    pipeline = VLAPickerPipeline(gui=True)
    
    # Spawn objects
    print(f"Spawning {'YCB' if args.ycb else 'primitive'} objects...")
    objects = pipeline.env.spawn_random_objects(num_objects=6, use_ycb=args.ycb)
    
    print("\nAvailable objects:")
    for name in objects.keys():
        print(f"  - {name}")
    
    print("\n" + "="*60)
    print("VLA-CLIP-PICKER - Interactive Demo (6-DoF Point-Cloud Grasping)")
    print("="*60)
    print("Type commands like: 'pick the red cube' or 'pick the mustard bottle'")
    print("Type 'reset' to reset robot")
    print("Type 'new' for new primitive scene")
    print("Type 'new ycb' for new YCB scene")
    print("Type 'quit' to exit")
    print("="*60 + "\n")
    
    while True:
        try:
            command = input(">>> ").strip().lower()
        except EOFError:
            break
            
        if command == 'quit':
            break
        elif command == 'reset':
            pipeline.env.reset_robot()
            print("Robot reset")
        elif command == 'new':
            objects = pipeline.env.spawn_random_objects(num_objects=6, use_ycb=False)
            pipeline.env.reset_robot()
            print("\nNew primitive scene! Objects:")
            for name in objects.keys():
                print(f"  - {name}")
        elif command == 'new ycb':
            objects = pipeline.env.spawn_random_objects(num_objects=6, use_ycb=True)
            pipeline.env.reset_robot()
            print("\nNew YCB scene! Objects:")
            for name in objects.keys():
                print(f"  - {name}")
        elif command.startswith('pick'):
            pipeline.execute_command(command)
        else:
            print("Invalid command. Use 'pick the <object>'")
    
    pipeline.close()
    print("Goodbye!")

if __name__ == "__main__":
    main()
