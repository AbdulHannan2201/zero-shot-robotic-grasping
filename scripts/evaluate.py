"""
Quantitative evaluation: measure success rate across many trials.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import VLAPickerPipeline
import numpy as np
import json
from datetime import datetime

def run_evaluation(num_trials=50):
    """Run evaluation over multiple random scenes."""
    pipeline = VLAPickerPipeline(gui=False)  # Headless for speed
    
    results = []
    
    for trial in range(num_trials):
        print(f"\nTrial {trial+1}/{num_trials}")
        
        # Spawn random scene
        objects = pipeline.env.spawn_random_objects(num_objects=5)
        pipeline.env.reset_robot()
        
        # Pick random object to test
        target_obj = np.random.choice(list(objects.keys()))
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
        'num_trials': num_trials,
        'success_rate': success_rate,
        'results': results
    }
    
    with open('evaluation_results.json', 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"Trials: {num_trials}")
    print(f"Success Rate: {success_rate*100:.1f}%")
    print(f"Results saved to: evaluation_results.json")
    
    pipeline.close()

if __name__ == "__main__":
    run_evaluation(num_trials=50)
