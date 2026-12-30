# step7_pose_intelligence_graph.py
# The core novelty of the system.
# Run this once to generate pose_graph.json
# Then import pose_graph_engine in Flask

import json
import numpy as np
import joblib

# ═══════════════════════════════════════════════════════════════
# THE POSE INTELLIGENCE GRAPH
# Every pose has:
#   - difficulty: 1(easiest) to 5(hardest)
#   - required_joints: which joints must be correct
#   - reference_angles: ideal angle ranges per joint
#   - failure_modes: specific joint failures → weakness → recommendation
#   - prerequisite_poses: what to master first
#   - progression_to: what this unlocks next
#   - shap_focus_joints: top joints from SHAP analysis
# ═══════════════════════════════════════════════════════════════

POSE_GRAPH = {

    "mountain_pose": {
        "difficulty": 1,
        "display_name": "Mountain Pose (Tadasana)",
        "description": "Foundation standing pose. Focus on posture and alignment.",
        "required_joints": [
            "ang_left_elbow", "ang_right_elbow",
            "ang_left_shoulder", "ang_right_shoulder",
            "ang_left_hip", "ang_right_hip",
            "ang_left_knee", "ang_right_knee"
        ],
        "reference_angles": {
            "ang_left_elbow": {"min": 10, "max": 180, "ideal": 147.1},
            "ang_right_elbow": {"min": 10, "max": 180, "ideal": 145.5},
            "ang_left_shoulder": {"min": 0, "max": 99.5, "ideal": 27.3},
            "ang_right_shoulder": {"min": 0, "max": 100.4, "ideal": 27.5},
            "ang_left_hip": {"min": 99.8, "max": 180, "ideal": 169.4},
            "ang_right_hip": {"min": 89.3, "max": 180, "ideal": 169.0},
            "ang_left_knee": {"min": 88.4, "max": 180, "ideal": 169.9},
            "ang_right_knee": {"min": 78.2, "max": 180, "ideal": 169.6},
        },

        "failure_modes": {
            "ang_left_shoulder": {
                "weakness": "poor_shoulder_alignment",
                "correction": "Roll your shoulders back and down. Imagine your shoulder blades sliding toward each other.",
                "recommend_pose": None   # base pose, no fallback
            },
            "ang_right_shoulder": {
                "weakness": "poor_shoulder_alignment",
                "correction": "Keep both shoulders level and relaxed away from your ears.",
                "recommend_pose": None
            },
            "ang_right_hip": {
                "weakness": "poor_hip_alignment",
                "correction": "Tuck your tailbone slightly and engage your core to straighten your hips.",
                "recommend_pose": None
            }
        },
        "prerequisite_poses": [],
        "progression_to": ["tree_pose", "warrior_1", "chair_pose"],
        "shap_focus_joints": ["ang_right_shoulder", "ang_left_shoulder", "ang_right_hip"]
    },

    "childs_pose": {
        "difficulty": 1,
        "display_name": "Child's Pose (Balasana)",
        "description": "Resting pose. Relieves back tension and restores energy.",
        "required_joints": ["ang_left_knee", "ang_right_knee", "ang_right_hip"],
        "reference_angles": {
            "ang_left_elbow": {"min": 47.5, "max": 180, "ideal": 143.5},
            "ang_right_elbow": {"min": 52.4, "max": 180, "ideal": 145.9},
            "ang_left_shoulder": {"min": 0, "max": 180, "ideal": 119.9},
            "ang_right_shoulder": {"min": 0, "max": 180, "ideal": 115.2},
            "ang_left_hip": {"min": 20, "max": 97.7, "ideal": 35.7},
            "ang_right_hip": {"min": 20, "max": 94.2, "ideal": 33.9},
            "ang_left_knee": {"min": 10, "max": 132.2, "ideal": 54.1},
            "ang_right_knee": {"min": 10, "max": 157.4, "ideal": 60.9},
        },
        "failure_modes": {
            "ang_left_knee": {
                "weakness": "knee_flexibility",
                "correction": "Place a folded blanket under your knees to reduce pressure. Sink your hips back gently.",
                "recommend_pose": None   # this is the base fallback
            },
            "ang_right_knee": {
                "weakness": "knee_flexibility",
                "correction": "Don't force the knees down. Let gravity do the work gradually.",
                "recommend_pose": None
            },
            "ang_right_hip": {
                "weakness": "hip_flexibility",
                "correction": "Widen your knees apart if hips won't sink to heels. Arms stretched forward.",
                "recommend_pose": None
            }
        },
        "prerequisite_poses": [],
        "progression_to": ["cat_cow", "cobra_pose"],
        "shap_focus_joints": ["ang_left_knee", "ang_right_knee", "ang_right_hip"]
    },

    "cat_cow": {
        "difficulty": 1,
        "display_name": "Cat-Cow Pose (Marjaryasana-Bitilasana)",
        "description": "Spinal warm-up. Alternates between arching and rounding the back.",
        "required_joints": ["ang_right_knee", "ang_left_knee"],
        "reference_angles": {
            "ang_left_elbow": {"min": 109.1, "max": 180, "ideal": 171.8},
            "ang_right_elbow": {"min": 138.7, "max": 180, "ideal": 173.7},
            "ang_left_shoulder": {"min": 14.5, "max": 127.4, "ideal": 70.9},
            "ang_right_shoulder": {"min": 12.0, "max": 132.7, "ideal": 72.4},
            "ang_left_hip": {"min": 44.1, "max": 180, "ideal": 112.5},
            "ang_right_hip": {"min": 49.1, "max": 171.7, "ideal": 110.4},
            "ang_left_knee": {"min": 27.2, "max": 157.8, "ideal": 92.5},
            "ang_right_knee": {"min": 26.2, "max": 154.1, "ideal": 90.1},
        },
        "failure_modes": {
            "ang_right_knee": {
                "weakness": "wrist_or_knee_pain",
                "correction": "Place a folded mat under your knees for cushioning. Keep wrists under shoulders.",
                "recommend_pose": "childs_pose"
            },
            "ang_left_knee": {
                "weakness": "wrist_or_knee_pain",
                "correction": "Keep your knees hip-width apart directly below your hips.",
                "recommend_pose": "childs_pose"
            }
        },
        "prerequisite_poses": ["childs_pose"],
        "progression_to": ["cobra_pose", "downward_dog"],
        "shap_focus_joints": ["ang_right_knee", "ang_left_knee"]
    },

    "cobra_pose": {
        "difficulty": 2,
        "display_name": "Cobra Pose (Bhujangasana)",
        "description": "Gentle backbend strengthening the spine and opening the chest.",
        "required_joints": ["ang_right_shoulder", "ang_left_shoulder"],
        "reference_angles": {
            "ang_left_elbow": {"min": 94.6, "max": 180, "ideal": 160.9},
            "ang_right_elbow": {"min": 73.7, "max": 180, "ideal": 159.0},
            "ang_left_shoulder": {"min": 0, "max": 77.4, "ideal": 15.3},
            "ang_right_shoulder": {"min": 0, "max": 86.2, "ideal": 16.6},
            "ang_left_hip": {"min": 41.2, "max": 180, "ideal": 116.0},
            "ang_right_hip": {"min": 37.9, "max": 180, "ideal": 117.0},
            "ang_left_knee": {"min": 66.0, "max": 180, "ideal": 155.1},
            "ang_right_knee": {"min": 56.8, "max": 180, "ideal": 154.0},
        },
        "failure_modes": {
            "ang_right_shoulder": {
                "weakness": "back_weakness",
                "correction": "Keep elbows close to your body. Lift only as high as comfortable without pain.",
                "recommend_pose": "cat_cow"
            },
            "ang_left_shoulder": {
                "weakness": "chest_tightness",
                "correction": "Press hands firmly into mat. Focus on opening your chest forward and up.",
                "recommend_pose": "cat_cow"
            },
            "ang_right_elbow": {
                "weakness": "arm_weakness",
                "correction": "Micro-bend your elbows. Don't lock them out — use your back muscles to lift.",
                "recommend_pose": "cat_cow"
            }
        },
        "prerequisite_poses": ["cat_cow"],
        "progression_to": ["bridge_pose", "downward_dog"],
        "shap_focus_joints": ["ang_right_shoulder", "ang_left_shoulder"]
    },

    "chair_pose": {
        "difficulty": 2,
        "display_name": "Chair Pose (Utkatasana)",
        "description": "Strengthens quads, glutes and core. Like sitting in an invisible chair.",
        "required_joints": ["ang_right_knee", "ang_left_shoulder"],
        "reference_angles": {
            "ang_left_elbow": {"min": 56.9, "max": 180, "ideal": 154.8},
            "ang_right_elbow": {"min": 40.3, "max": 180, "ideal": 149.9},
            "ang_left_shoulder": {"min": 7.6, "max": 180, "ideal": 137.9},
            "ang_right_shoulder": {"min": 7.7, "max": 180, "ideal": 135.9},
            "ang_left_hip": {"min": 20, "max": 180, "ideal": 98.0},
            "ang_right_hip": {"min": 20, "max": 180, "ideal": 97.9},
            "ang_left_knee": {"min": 10, "max": 180, "ideal": 102.2},
            "ang_right_knee": {"min": 10, "max": 180, "ideal": 95.4},
        },
        "failure_modes": {
            "ang_right_knee": {
                "weakness": "quad_weakness",
                "correction": "Make sure knees don't go past your toes. Sit back as if into a chair behind you.",
                "recommend_pose": "mountain_pose"
            },
            "ang_left_shoulder": {
                "weakness": "shoulder_flexibility",
                "correction": "Reach arms straight up beside your ears. Keep shoulders away from ears.",
                "recommend_pose": "mountain_pose"
            },
            "ang_right_hip": {
                "weakness": "hip_flexor_tightness",
                "correction": "Hinge deeper at the hips. Weight should be in your heels not your toes.",
                "recommend_pose": "mountain_pose"
            }
        },
        "prerequisite_poses": ["mountain_pose"],
        "progression_to": ["warrior_1", "plank_pose"],
        "shap_focus_joints": ["ang_right_knee", "ang_left_shoulder"]
    },

    "bridge_pose": {
        "difficulty": 2,
        "display_name": "Bridge Pose (Setu Bandhasana)",
        "description": "Strengthens glutes and back. Opens the chest and hip flexors.",
        "required_joints": ["ang_right_knee", "ang_left_knee", "ang_right_hip"],
        "reference_angles": {
            "ang_left_elbow": {"min": 76.1, "max": 180, "ideal": 155.4},
            "ang_right_elbow": {"min": 79.2, "max": 180, "ideal": 158.7},
            "ang_left_shoulder": {"min": 0, "max": 142.6, "ideal": 60.4},
            "ang_right_shoulder": {"min": 0, "max": 142.1, "ideal": 60.4},
            "ang_left_hip": {"min": 31.2, "max": 180, "ideal": 147.1},
            "ang_right_hip": {"min": 51.2, "max": 180, "ideal": 151.5},
            "ang_left_knee": {"min": 10, "max": 158.0, "ideal": 62.1},
            "ang_right_knee": {"min": 10, "max": 161.9, "ideal": 60.3},
        },
        "failure_modes": {
            "ang_right_knee": {
                "weakness": "glute_weakness",
                "correction": "Press feet firmly into the mat. Squeeze your glutes to lift hips higher.",
                "recommend_pose": "cobra_pose"
            },
            "ang_left_knee": {
                "weakness": "knee_instability",
                "correction": "Keep knees directly over ankles, hip-width apart. Don't let them splay outward.",
                "recommend_pose": "cobra_pose"
            },
            "ang_right_hip": {
                "weakness": "hip_flexor_tightness",
                "correction": "Lift your hips until your thighs are parallel to the floor. Tuck chin slightly.",
                "recommend_pose": "cobra_pose"
            }
        },
        "prerequisite_poses": ["cobra_pose"],
        "progression_to": ["seated_forward_bend"],
        "shap_focus_joints": ["ang_right_knee", "ang_left_knee", "ang_right_hip"]
    },

    "downward_dog": {
        "difficulty": 2,
        "display_name": "Downward Dog (Adho Mukha Svanasana)",
        "description": "Full body stretch. Builds strength and flexibility simultaneously.",
        "required_joints": ["ang_left_knee", "ang_right_knee", "ang_right_shoulder"],
        "reference_angles": {
            "ang_left_elbow": {"min": 108.1, "max": 180, "ideal": 165.2},
            "ang_right_elbow": {"min": 126.1, "max": 180, "ideal": 165.0},
            "ang_left_shoulder": {"min": 105.3, "max": 180, "ideal": 168.2},
            "ang_right_shoulder": {"min": 112.7, "max": 180, "ideal": 168.5},
            "ang_left_hip": {"min": 20, "max": 120.9, "ideal": 60.0},
            "ang_right_hip": {"min": 20, "max": 128.4, "ideal": 62.6},
            "ang_left_knee": {"min": 118.6, "max": 180, "ideal": 174.8},
            "ang_right_knee": {"min": 123.4, "max": 180, "ideal": 174.6},
        },
        "failure_modes": {
            "ang_left_knee": {
                "weakness": "hamstring_tightness",
                "correction": "Bend your knees generously. Focus on a flat back over straight legs.",
                "recommend_pose": "cat_cow"
            },
            "ang_right_knee": {
                "weakness": "hamstring_tightness",
                "correction": "Pedal your feet alternately to warm up hamstrings before straightening.",
                "recommend_pose": "cat_cow"
            },
            "ang_right_shoulder": {
                "weakness": "shoulder_weakness",
                "correction": "Spread fingers wide. Press through all knuckles especially the index finger.",
                "recommend_pose": "cobra_pose"
            }
        },
        "prerequisite_poses": ["cat_cow", "cobra_pose"],
        "progression_to": ["triangle_pose", "plank_pose"],
        "shap_focus_joints": ["ang_left_knee", "ang_right_knee", "ang_right_shoulder"]
    },

    "tree_pose": {
        "difficulty": 3,
        "display_name": "Tree Pose (Vrikshasana)",
        "description": "Balance pose. Builds focus, stability and hip flexibility.",
        "required_joints": ["ang_right_knee", "ang_right_shoulder"],
        "reference_angles": {
            "ang_left_elbow": {"min": 10, "max": 180, "ideal": 106.7},
            "ang_right_elbow": {"min": 10, "max": 180, "ideal": 104.5},
            "ang_left_shoulder": {"min": 0, "max": 180, "ideal": 114.8},
            "ang_right_shoulder": {"min": 0, "max": 180, "ideal": 115.3},
            "ang_left_hip": {"min": 48.9, "max": 180, "ideal": 148.0},
            "ang_right_hip": {"min": 43.8, "max": 180, "ideal": 144.6},
            "ang_left_knee": {"min": 10, "max": 180, "ideal": 110.4},
            "ang_right_knee": {"min": 10, "max": 180, "ideal": 109.0},
        },
        "failure_modes": {
            "ang_right_knee": {
                "weakness": "hip_flexibility",
                "correction": "Place foot on calf instead of thigh if hip is too tight. Never on the knee joint.",
                "recommend_pose": "mountain_pose"
            },
            "ang_right_shoulder": {
                "weakness": "arm_balance",
                "correction": "Press palms together at chest first. Raise arms only when balance is stable.",
                "recommend_pose": "mountain_pose"
            }
        },
        "prerequisite_poses": ["mountain_pose"],
        "progression_to": ["ardha_chandrasana"],
        "shap_focus_joints": ["ang_right_knee", "ang_right_shoulder"]
    },

    "warrior_1": {
        "difficulty": 3,
        "display_name": "Warrior I (Virabhadrasana I)",
        "description": "Powerful standing pose building leg strength and hip flexibility.",
        "required_joints": ["ang_right_shoulder", "ang_left_shoulder"],
        "reference_angles": {
            "ang_left_elbow": {"min": 72.9, "max": 180, "ideal": 153.9},
            "ang_right_elbow": {"min": 84.9, "max": 180, "ideal": 157.0},
            "ang_left_shoulder": {"min": 19.9, "max": 180, "ideal": 145.9},
            "ang_right_shoulder": {"min": 37.5, "max": 180, "ideal": 150.8},
            "ang_left_hip": {"min": 35.8, "max": 180, "ideal": 114.1},
            "ang_right_hip": {"min": 41.1, "max": 178.9, "ideal": 110.0},
            "ang_left_knee": {"min": 25.5, "max": 180, "ideal": 137.3},
            "ang_right_knee": {"min": 35.3, "max": 180, "ideal": 141.3},
        },
        "failure_modes": {
            "ang_right_shoulder": {
                "weakness": "shoulder_tightness",
                "correction": "Keep arms shoulder-width apart if palms can't touch. Reach actively upward.",
                "recommend_pose": "chair_pose"
            },
            "ang_left_shoulder": {
                "weakness": "upper_body_weakness",
                "correction": "Square your hips forward. Both hip bones should face the front of the mat.",
                "recommend_pose": "chair_pose"
            },
            "ang_right_knee": {
                "weakness": "quad_weakness",
                "correction": "Front knee should be directly over ankle. Bend to 90° for full pose.",
                "recommend_pose": "chair_pose"
            }
        },
        "prerequisite_poses": ["chair_pose", "mountain_pose"],
        "progression_to": ["warrior_2"],
        "shap_focus_joints": ["ang_right_shoulder", "ang_left_shoulder"]
    },

    "plank_pose": {
        "difficulty": 3,
        "display_name": "Plank Pose",
        "description": "Core strength builder. Full body alignment and endurance.",
        "required_joints": ["ang_right_hip", "ang_left_hip", "ang_right_knee"],
        "reference_angles": {
            "ang_left_elbow": {"min": 64.7, "max": 180, "ideal": 162.0},
            "ang_right_elbow": {"min": 64.8, "max": 180, "ideal": 161.1},
            "ang_left_shoulder": {"min": 0, "max": 168.5, "ideal": 79.4},
            "ang_right_shoulder": {"min": 0, "max": 164.7, "ideal": 78.6},
            "ang_left_hip": {"min": 62.4, "max": 180, "ideal": 156.3},
            "ang_right_hip": {"min": 76.9, "max": 180, "ideal": 157.8},
            "ang_left_knee": {"min": 78.1, "max": 180, "ideal": 166.8},
            "ang_right_knee": {"min": 83.1, "max": 180, "ideal": 167.5},
        },
        "failure_modes": {
            "ang_right_hip": {
                "weakness": "core_weakness",
                "correction": "Don't let hips sag or pike up. Body should form one straight line head to heel.",
                "recommend_pose": "chair_pose"
            },
            "ang_left_hip": {
                "weakness": "core_weakness",
                "correction": "Engage your core by drawing navel toward spine. Squeeze glutes.",
                "recommend_pose": "chair_pose"
            },
            "ang_right_knee": {
                "weakness": "full_body_weakness",
                "correction": "Drop to knee plank to build strength. Keep hips level even in modified version.",
                "recommend_pose": "chair_pose"
            }
        },
        "prerequisite_poses": ["chair_pose", "downward_dog"],
        "progression_to": ["downward_dog"],
        "shap_focus_joints": ["ang_right_hip", "ang_left_hip", "ang_right_knee"]
    },

    "warrior_2": {
        "difficulty": 3,
        "display_name": "Warrior II (Virabhadrasana II)",
        "description": "Hip-opening standing pose. Builds strength and stamina.",
        "required_joints": ["ang_right_shoulder", "ang_left_shoulder"],
        "reference_angles": {
            "ang_left_elbow": {"min": 110.3, "max": 180, "ideal": 171.3},
            "ang_right_elbow": {"min": 112.8, "max": 180, "ideal": 171.4},
            "ang_left_shoulder": {"min": 31.5, "max": 158.8, "ideal": 95.2},
            "ang_right_shoulder": {"min": 41.5, "max": 155.9, "ideal": 98.7},
            "ang_left_hip": {"min": 49.9, "max": 180, "ideal": 123.8},
            "ang_right_hip": {"min": 38.9, "max": 180, "ideal": 114.8},
            "ang_left_knee": {"min": 51.3, "max": 180, "ideal": 152.1},
            "ang_right_knee": {"min": 35.3, "max": 180, "ideal": 135.1},
        },
        "failure_modes": {
            "ang_right_shoulder": {
                "weakness": "arm_endurance",
                "correction": "Arms parallel to floor, reaching actively in opposite directions. Relax shoulders down.",
                "recommend_pose": "warrior_1"
            },
            "ang_left_shoulder": {
                "weakness": "shoulder_endurance",
                "correction": "Keep your torso directly over your hips, not leaning forward or back.",
                "recommend_pose": "warrior_1"
            },
            "ang_right_knee": {
                "weakness": "hip_opening",
                "correction": "Front knee tracks over second toe. Open hips wide to the side of the mat.",
                "recommend_pose": "warrior_1"
            }
        },
        "prerequisite_poses": ["warrior_1"],
        "progression_to": ["triangle_pose", "ardha_chandrasana"],
        "shap_focus_joints": ["ang_right_shoulder", "ang_left_shoulder"]
    },

    "triangle_pose": {
        "difficulty": 3,
        "display_name": "Triangle Pose (Trikonasana)",
        "description": "Side stretch and hamstring opener. Requires balance and flexibility.",
        "required_joints": ["ang_right_knee", "ang_left_knee"],
        "reference_angles": {
            "ang_left_elbow": {"min": 101.8, "max": 180, "ideal": 166.5},
            "ang_right_elbow": {"min": 104.5, "max": 180, "ideal": 165.5},
            "ang_left_shoulder": {"min": 29.5, "max": 176.8, "ideal": 103.2},
            "ang_right_shoulder": {"min": 24.9, "max": 175.6, "ideal": 100.3},
            "ang_left_hip": {"min": 20, "max": 180, "ideal": 117.9},
            "ang_right_hip": {"min": 20, "max": 180, "ideal": 91.6},
            "ang_left_knee": {"min": 118.6, "max": 180, "ideal": 169.0},
            "ang_right_knee": {"min": 118.4, "max": 180, "ideal": 169.9},
        },
        "failure_modes": {
            "ang_right_knee": {
                "weakness": "hamstring_tightness",
                "correction": "Micro-bend the front knee if hamstrings are tight. Straighten gradually over time.",
                "recommend_pose": "downward_dog"
            },
            "ang_left_knee": {
                "weakness": "leg_strength",
                "correction": "Press outer edge of back foot firmly into mat. Keep back leg strong and straight.",
                "recommend_pose": "downward_dog"
            },
            "ang_right_hip": {
                "weakness": "side_body_tightness",
                "correction": "Hinge from the hip not the waist. Reach your front arm forward before tilting down.",
                "recommend_pose": "downward_dog"
            }
        },
        "prerequisite_poses": ["downward_dog", "warrior_2"],
        "progression_to": ["ardha_chandrasana"],
        "shap_focus_joints": ["ang_right_knee", "ang_left_knee"]
    },

    "seated_forward_bend": {
        "difficulty": 3,
        "display_name": "Seated Forward Bend (Paschimottanasana)",
        "description": "Deep hamstring and back stretch. Requires significant flexibility.",
        "required_joints": ["ang_right_hip", "ang_left_hip", "ang_right_knee"],
        "reference_angles": {
            "ang_left_elbow": {"min": 10, "max": 180, "ideal": 120.5},
            "ang_right_elbow": {"min": 22.4, "max": 180, "ideal": 125.7},
            "ang_left_shoulder": {"min": 0, "max": 170.8, "ideal": 79.5},
            "ang_right_shoulder": {"min": 0, "max": 166.3, "ideal": 81.2},
            "ang_left_hip": {"min": 20, "max": 149.0, "ideal": 49.5},
            "ang_right_hip": {"min": 20, "max": 121.1, "ideal": 44.9},
            "ang_left_knee": {"min": 30.1, "max": 180, "ideal": 151.7},
            "ang_right_knee": {"min": 33.3, "max": 180, "ideal": 152.0},
        },
        "failure_modes": {
            "ang_right_hip": {
                "weakness": "hamstring_tightness",
                "correction": "Bend knees generously and hold shins. Hinge from hips not waist. Use a strap.",
                "recommend_pose": "downward_dog"
            },
            "ang_left_hip": {
                "weakness": "lower_back_tightness",
                "correction": "Sit on a folded blanket to tilt pelvis forward. Don't round the lower back.",
                "recommend_pose": "downward_dog"
            },
            "ang_right_knee": {
                "weakness": "hamstring_tightness",
                "correction": "Never lock knees. Keep a slight bend and gradually work toward straight.",
                "recommend_pose": "downward_dog"
            }
        },
        "prerequisite_poses": ["downward_dog", "bridge_pose"],
        "progression_to": ["ardha_chandrasana"],
        "shap_focus_joints": ["ang_right_hip", "ang_left_hip", "ang_right_knee"]
    },

    "ardha_chandrasana": {
        "difficulty": 5,
        "display_name": "Half Moon Pose (Ardha Chandrasana)",
        "description": "Advanced balance pose requiring strength, flexibility and focus.",
        "required_joints": ["ang_right_knee", "ang_left_knee"],
        "reference_angles": {
            "ang_left_elbow": {"min": 100.0, "max": 180, "ideal": 165.3},
            "ang_right_elbow": {"min": 96.8, "max": 180, "ideal": 165.8},
            "ang_left_shoulder": {"min": 22.9, "max": 170.1, "ideal": 96.5},
            "ang_right_shoulder": {"min": 23.5, "max": 169.1, "ideal": 96.3},
            "ang_left_hip": {"min": 20, "max": 180, "ideal": 124.6},
            "ang_right_hip": {"min": 20, "max": 180, "ideal": 115.2},
            "ang_left_knee": {"min": 121.0, "max": 180, "ideal": 172.3},
            "ang_right_knee": {"min": 116.7, "max": 180, "ideal": 171.0},
        },
        "failure_modes": {
            "ang_right_knee": {
                "weakness": "balance_instability",
                "correction": "Use a block under your lower hand. Focus gaze on one point on the floor.",
                "recommend_pose": "warrior_2"
            },
            "ang_left_knee": {
                "weakness": "hip_strength",
                "correction": "Engage your standing leg's glute strongly. Lift top leg actively from the hip.",
                "recommend_pose": "tree_pose"
            },
            "ang_right_shoulder": {
                "weakness": "upper_body_balance",
                "correction": "Keep bottom hand lightly touching floor or block. Top arm reaches straight up.",
                "recommend_pose": "warrior_2"
            }
        },
        "prerequisite_poses": ["warrior_2", "tree_pose", "triangle_pose"],
        "progression_to": [],
        "shap_focus_joints": ["ang_right_knee", "ang_left_knee"]
    }
}

# ═══════════════════════════════════════════════════════════════
# FAILURE MAPPER ENGINE
# Given detected joint angles → find what failed → recommend
# ═══════════════════════════════════════════════════════════════

def get_tolerance_multiplier(user_level, user_age):
    """
    Returns angle tolerance multiplier based on user profile.
    Beginners and older users get more tolerance.
    """
    level_mult = {"beginner": 2.0, "intermediate": 1.4, "advanced": 1.0}
    age_mult   = 1.3 if user_age > 50 else 1.1 if user_age > 35 else 1.0
    return level_mult.get(user_level, 1.0) * age_mult

def analyse_pose(
    pose_name,
    detected_angles,
    user_level="beginner",
    user_age=25,
    injury_flags=None
):
    """
    Core function: given a pose and detected joint angles,
    returns failures, corrections, and recommendations.

    Args:
        pose_name       : string, must match POSE_GRAPH key
        detected_angles : dict of {joint_name: angle_in_degrees}
        user_level      : 'beginner' | 'intermediate' | 'advanced'
        user_age        : int
        injury_flags    : list of strings e.g. ['bad_knee', 'back_pain']

    Returns:
        dict with keys: status, failures, corrections,
                        recommend_pose, display_name, score
    """
    if injury_flags is None:
        injury_flags = []

    if pose_name not in POSE_GRAPH:
        return {"status": "unknown_pose", "failures": [], "score": 0}

    pose_data  = POSE_GRAPH[pose_name]
    tolerance  = get_tolerance_multiplier(user_level, user_age)
    failures   = []
    corrections= []
    recommend  = None
    total_joints_checked = 0
    joints_passed        = 0

    for joint, ref in pose_data["reference_angles"].items():
        if joint not in detected_angles:
            continue

        detected = detected_angles[joint]
        ideal    = ref["ideal"]
        margin   = (ref["max"] - ref["min"]) / 2 * tolerance

        # Injury override: widen tolerance for affected joints
        if "bad_knee" in injury_flags and "knee" in joint:
            margin *= 1.4
        if "back_pain" in injury_flags and "hip" in joint:
            margin *= 1.3
        if "shoulder_injury" in injury_flags and "shoulder" in joint:
            margin *= 1.4

        total_joints_checked += 1
        deviation = abs(detected - ideal)

        if deviation <= margin:
            joints_passed += 1
        else:
            # This joint failed — find the failure mode
            if joint in pose_data["failure_modes"]:
                fm = pose_data["failure_modes"][joint]
                direction = "more" if detected < ideal else "less"
                failures.append({
                    "joint":      joint,
                    "detected":   round(detected, 1),
                    "ideal":      ideal,
                    "deviation":  round(deviation, 1),
                    "direction":  direction,
                    "weakness":   fm["weakness"],
                    "correction": fm["correction"]
                })
                corrections.append(fm["correction"])
                if fm["recommend_pose"] and not recommend:
                    recommend = fm["recommend_pose"]

    # Compute score: % of joints within tolerance
    score = round((joints_passed / total_joints_checked * 100)
                  if total_joints_checked > 0 else 0, 1)

    # If score very low → recommend prerequisite pose instead
    if score < 50 and pose_data["prerequisite_poses"]:
        recommend = pose_data["prerequisite_poses"][0]

    return {
        "status": "pass" if score >= 50 else "fail",
        "score":         score,
        "display_name":  pose_data["display_name"],
        "difficulty":    pose_data["difficulty"],
        "failures":      failures,
        "corrections":   corrections[:3],   # top 3 corrections max
        "recommend_pose": recommend,
        "recommend_display": (
            POSE_GRAPH[recommend]["display_name"]
            if recommend and recommend in POSE_GRAPH else None
        ),
        "progression_to": pose_data["progression_to"],
        "joints_checked": total_joints_checked,
        "joints_passed":  joints_passed
    }

# ── Save graph to JSON ───────────────────────────────────────────────
if __name__ == "__main__":
    with open("pose_graph.json", "w") as f:
        # Save only the static graph data, not functions
        json.dump(POSE_GRAPH, f, indent=2)
    print("✅ Pose Intelligence Graph saved to pose_graph.json")
    print(f"   Total poses: {len(POSE_GRAPH)}")

    # ── Quick sanity test ────────────────────────────────────────────
    print("\n🧪 Running sanity test on tree_pose...")
    test_angles = {
        "ang_right_knee":     40,   # good — in range
        "ang_left_knee":      175,  # good
        "ang_right_shoulder": 120,  # bad — too low, arms not raised
        "ang_left_shoulder":  125,  # bad
    }
    result = analyse_pose("tree_pose", test_angles,
                          user_level="beginner", user_age=22)
    print(f"   Status   : {result['status']}")
    print(f"   Score    : {result['score']}%")
    print(f"   Failures : {[f['joint'] for f in result['failures']]}")
    print(f"   Recommend: {result['recommend_display']}")
    print(f"   Top fix  : {result['corrections'][0] if result['corrections'] else 'None'}")

    print("\n🧪 Testing ardha_chandrasana with beginner + bad_knee...")
    test_angles2 = {
        "ang_right_knee":     145,  # bad for this pose
        "ang_left_knee":      140,  # bad
        "ang_right_shoulder": 160,  # ok
        "ang_right_hip":      95,   # ok
    }
    result2 = analyse_pose("ardha_chandrasana", test_angles2,
                           user_level="beginner", user_age=22,
                           injury_flags=["bad_knee"])
    print(f"   Status   : {result2['status']}")
    print(f"   Score    : {result2['score']}%")
    print(f"   Recommend: {result2['recommend_display']}")
    print(f"   Top fix  : {result2['corrections'][0] if result2['corrections'] else 'None'}")

    print("\n✅ Pose Intelligence Graph ready!")
    print("   Import pose_graph_engine.py in your Flask app")
    print("▶️  Next: run step8_joint_deviation_engine.py")