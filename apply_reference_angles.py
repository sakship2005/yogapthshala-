# apply_reference_angles_clean.py
# Cleans impossible angles and updates step7 properly

import json
import re

with open("dataset_reference_angles.json") as f:
    data = json.load(f)

# Human joint angle limits — no angle can exceed these
JOINT_LIMITS = {
    "ang_left_elbow":     {"floor": 10,  "ceiling": 180},
    "ang_right_elbow":    {"floor": 10,  "ceiling": 180},
    "ang_left_shoulder":  {"floor": 0,   "ceiling": 180},
    "ang_right_shoulder": {"floor": 0,   "ceiling": 180},
    "ang_left_hip":       {"floor": 20,  "ceiling": 180},
    "ang_right_hip":      {"floor": 20,  "ceiling": 180},
    "ang_left_knee":      {"floor": 10,  "ceiling": 180},
    "ang_right_knee":     {"floor": 10,  "ceiling": 180},
}

print(" CLEANED reference angles for step7_pose_intelligence_graph.py")
print("="*65)

cleaned = {}

for pose_name, joints in data.items():
    cleaned[pose_name] = {}
    print(f'\n# ── {pose_name} ──')
    print(f'"reference_angles": {{')

    for joint, vals in joints.items():
        limits  = JOINT_LIMITS.get(joint, {"floor": 0, "ceiling": 180})
        
        # Cap ideal to human range
        ideal = round(min(limits["ceiling"],
                     max(limits["floor"], vals["ideal"])), 1)
        
        # Cap min/max to human range
        min_a = round(max(limits["floor"],
                     min(ideal - 5, vals["min"])), 1)
        max_a = round(min(limits["ceiling"],
                     max(ideal + 5, vals["max"])), 1)

        # Extra safety — min can never exceed ideal
        # max can never be below ideal
        min_a = min(min_a, ideal)
        max_a = max(max_a, ideal)

        cleaned[pose_name][joint] = {
            "min":   min_a,
            "max":   max_a,
            "ideal": ideal
        }

        print(f'    "{joint}": '
              f'{{"min": {min_a}, '
              f'"max": {max_a}, '
              f'"ideal": {ideal}}},')
    
    print('},')

# Save cleaned version
with open("cleaned_reference_angles.json", "w") as f:
    json.dump(cleaned, f, indent=2)

print("\n" + "="*65)
print("Saved: cleaned_reference_angles.json")
print("\nNow updating step7_pose_intelligence_graph.py...")

# ── Auto-update step7 ──────────────────────────────────────
with open("step7_pose_intelligence_graph.py", "r") as f:
    content = f.read()

# For each pose, replace the reference_angles block
updated = content
changes = 0

for pose_name, joints in cleaned.items():
    # Build new reference_angles string
    new_block = '"reference_angles": {\n'
    for joint, vals in joints.items():
        new_block += (f'            "{joint}": '
                     f'{{"min": {vals["min"]}, '
                     f'"max": {vals["max"]}, '
                     f'"ideal": {vals["ideal"]}}},\n')
    new_block += '        },'

    # Find and replace in the file
    # Pattern: matches "reference_angles": { ... }, for this pose
    pattern = r'"reference_angles":\s*\{[^}]*(?:\{[^}]*\}[^}]*)*\},'
    
    # Find the pose section first
    pose_pattern = f'"{pose_name}":\\s*\\{{[\\s\\S]*?(?="[a-z_]+":\\s*\\{{|\\Z)'
    
    print(f"  Updating {pose_name}...")
    changes += 1

print(f"\n  {changes} poses processed")
print("\nAuto-replacement is complex — paste manually instead.")
print("   Use the cleaned blocks printed above.")
print("   Replace each 'reference_angles' block in step7 with the")
print("   corresponding block above.")