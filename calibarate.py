# extract_reference_angles_from_dataset.py
# Uses your actual training data to compute reference angles
# Much better than manual calibration

import pandas as pd
import numpy as np
import json

CSV_PATH = "landmarks_dataset.csv"

# Load dataset
df = pd.read_csv(CSV_PATH)

JOINT_COLS = [
    "ang_left_elbow",
    "ang_right_elbow", 
    "ang_left_shoulder",
    "ang_right_shoulder",
    "ang_left_hip",
    "ang_right_hip",
    "ang_left_knee",
    "ang_right_knee",
]

# How lenient to make the ranges
# 2.0 = mean ± 2 std (covers 95% of real samples)
# 2.5 = even more lenient (recommended)
# Add extra buffer on top
STD_MULTIPLIER = 2.5
EXTRA_BUFFER   = 20.0  # extra degrees on each side

print("📊 Computing reference angles from training dataset...")
print("="*60)

reference_angles = {}

for pose_name in df["label"].unique():
    pose_df = df[df["label"] == pose_name]
    n       = len(pose_df)
    
    reference_angles[pose_name] = {}
    print(f"\n{pose_name.replace('_',' ').title()} ({n} samples):")
    
    for joint in JOINT_COLS:
        if joint not in pose_df.columns:
            continue
            
        values = pose_df[joint].dropna()
        if len(values) == 0:
            continue
        
        mean = float(values.mean())
        std  = float(values.std())
        
        # Range = mean ± (2.5 * std) + 20° buffer
        min_a = round(max(0,   mean - STD_MULTIPLIER * std - EXTRA_BUFFER), 1)
        max_a = round(min(360, mean + STD_MULTIPLIER * std + EXTRA_BUFFER), 1)
        ideal = round(mean, 1)
        
        reference_angles[pose_name][joint] = {
            "min":   min_a,
            "max":   max_a,
            "ideal": ideal,
            "std":   round(std, 1),
            "n":     int(len(values))
        }
        
        print(f"  {joint:<25} "
              f"ideal={ideal:>6.1f}°  "
              f"range=[{min_a:>5.1f}, {max_a:>5.1f}]  "
              f"std={std:>4.1f}°")

# Save
with open("dataset_reference_angles.json", "w") as f:
    json.dump(reference_angles, f, indent=2)

print("\n" + "="*60)
print("✅ Saved: dataset_reference_angles.json")
print(f"   Poses processed: {len(reference_angles)}")
print("\n▶️  Run apply_reference_angles.py next")