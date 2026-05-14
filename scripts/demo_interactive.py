"""
Interactive demo: type commands and watch the robot execute.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import VLAPickerPipeline

def main():
    # Initialize pipeline
    pipeline = VLAPickerPipeline(gui=True)
    
    # Spawn random objects
    print("Spawning objects...")
    objects = pipeline.env.spawn_random_objects(num_objects=6)
    
    print("\nAvailable objects:")
    for name in objects.keys():
        print(f"  - {name}")
    
    print("\n" + "="*60)
    print("VLA-CLIP-PICKER - Interactive Demo")
    print("="*60)
    print("Type commands like: 'pick the red cube'")
    print("Type 'reset' to reset robot")
    print("Type 'new' for new scene")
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
            objects = pipeline.env.spawn_random_objects(num_objects=6)
            pipeline.env.reset_robot()
            print("\nNew scene! Objects:")
            for name in objects.keys():
                print(f"  - {name}")
        elif command.startswith('pick'):
            pipeline.execute_command(command)
        else:
            print("Invalid command. Use 'pick the <color> <shape>'")
    
    pipeline.close()
    print("Goodbye!")

if __name__ == "__main__":
    main()
