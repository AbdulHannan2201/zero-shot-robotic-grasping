"""
Quantitative evaluation: measure success rate across many trials on YCB dataset vs Primitives.
"""

import sys
import os
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import VLAPickerPipeline
import numpy as np
import json
from datetime import datetime

def run_evaluation(num_trials=20, use_ycb=True, gui=False):
    """Run evaluation over multiple random scenes using primitive or YCB objects."""
    pipeline = VLAPickerPipeline(gui=gui)
    
    results = []
    
    print(f"Starting Benchmark on {'YCB Dataset' if use_ycb else 'Primitive Shapes'}...")
    print(f"Evaluating 6-DoF depth-aware grasp pose planner over {num_trials} trials.")
    
    for trial in range(num_trials):
        print(f"\nTrial {trial+1}/{num_trials}")
        
        # Spawn random scene
        objects = pipeline.env.spawn_random_objects(num_objects=4, use_ycb=use_ycb)
        pipeline.env.reset_robot()
        
        if not objects:
            print("⚠️ Spawn failed, skipping trial")
            continue
            
        # Pick random object to test
        target_obj = np.random.choice(list(objects.keys()))
        
        if use_ycb:
            command = f"pick the {target_obj}"
        else:
            color = objects[target_obj]['color']
            shape = objects[target_obj]['shape']
            command = f"pick the {color} {shape}"
            
        # Execute
        success = pipeline.execute_command(command, visualize=False)
        
        results.append({
            'trial': trial,
            'command': command,
            'success': success,
            'num_objects': len(objects)
        })
    
    # Compute metrics
    success_rate = np.mean([r['success'] for r in results])
    
    # Save results
    output = {
        'date': datetime.now().isoformat(),
        'dataset': 'YCB' if use_ycb else 'Primitives',
        'num_trials': num_trials,
        'success_rate': success_rate,
        'results': results
    }
    
    filename = 'benchmark_ycb_results.json' if use_ycb else 'benchmark_primitive_results.json'
    with open(filename, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"EVALUATION COMPLETE ({'YCB' if use_ycb else 'Primitives'})")
    print(f"{'='*60}")
    print(f"Trials: {num_trials}")
    print(f"Success Rate: {success_rate*100:.1f}%")
    print(f"Results saved to: {filename}")
    
    pipeline.close()
    return success_rate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate VLA pipeline on YCB or Primitive dataset.")
    parser.add_argument("--trials", type=int, default=20, help="Number of trials to run.")
    parser.add_argument("--primitives", action="store_true", help="Evaluate on primitives instead of YCB.")
    parser.add_argument("--gui", action="store_true", help="Show the simulation GUI in real-time.")
    args = parser.parse_args()
    
    run_evaluation(num_trials=args.trials, use_ycb=not args.primitives, gui=args.gui)
