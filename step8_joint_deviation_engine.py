# step8_joint_deviation_engine.py
# This is the real-time engine that runs during webcam sessions.
# Import this in Flask — do NOT run standalone in production.

import numpy as np
import mediapipe as mp
import cv2
import json
import joblib
import os
from collections import deque

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Load models once at startup ──────────────────────────────────────
model   = joblib.load(os.path.join(SCRIPT_DIR, "yoga_stacked_model.pkl"))
encoder = joblib.load(os.path.join(SCRIPT_DIR, "yoga_label_encoder.pkl"))
scaler  = joblib.load(os.path.join(SCRIPT_DIR, "yoga_scaler.pkl"))

with open(os.path.join(SCRIPT_DIR, "pose_graph.json")) as f:
    POSE_GRAPH = json.load(f)

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose_detector = mp_pose.Pose(
    static_image_mode=False,     # video mode — faster
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ── MediaPipe landmark index → name ─────────────────────────────────
LANDMARK_NAMES = {
    0:"nose",11:"left_shoulder",12:"right_shoulder",
    13:"left_elbow",14:"right_elbow",15:"left_wrist",16:"right_wrist",
    23:"left_hip",24:"right_hip",25:"left_knee",26:"right_knee",
    27:"left_ankle",28:"right_ankle"
}

# ═══════════════════════════════════════════════════════════════
# FEATURE EXTRACTION (must match step3 exactly)
# ═══════════════════════════════════════════════════════════════

def compute_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc  = a - b, c - b
    cosine  = np.dot(ba, bc) / (
        np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

def compute_joint_angles(lm):
    def p(i): return [lm[i].x, lm[i].y]
    return {
        "ang_left_elbow":     compute_angle(p(11), p(13), p(15)),
        "ang_right_elbow":    compute_angle(p(12), p(14), p(16)),
        "ang_left_shoulder":  compute_angle(p(13), p(11), p(23)),
        "ang_right_shoulder": compute_angle(p(14), p(12), p(24)),
        "ang_left_hip":       compute_angle(p(11), p(23), p(25)),
        "ang_right_hip":      compute_angle(p(12), p(24), p(26)),
        "ang_left_knee":      compute_angle(p(23), p(25), p(27)),
        "ang_right_knee":     compute_angle(p(24), p(26), p(28)),
    }

def compute_limb_ratios(lm):
    def d(i, j):
        return np.sqrt((lm[i].x-lm[j].x)**2 + (lm[i].y-lm[j].y)**2)
    torso = d(11, 23) + 1e-6
    return {
        "ratio_upper_arm_L": d(11,13)/torso,
        "ratio_lower_arm_L": d(13,15)/torso,
        "ratio_upper_arm_R": d(12,14)/torso,
        "ratio_lower_arm_R": d(14,16)/torso,
        "ratio_upper_leg_L": d(23,25)/torso,
        "ratio_upper_leg_R": d(24,26)/torso,
    }

def extract_features_from_landmarks(landmarks):
    """Same 113-feature pipeline as training."""
    lm  = landmarks.landmark
    hip = lm[23]
    row = []
    for pt in lm:
        row.extend([pt.x-hip.x, pt.y-hip.y, pt.z-hip.z])
    angles = compute_joint_angles(lm)
    ratios = compute_limb_ratios(lm)
    for v in angles.values(): row.append(v)
    for v in ratios.values(): row.append(v)
    return np.array(row), angles

# ═══════════════════════════════════════════════════════════════
# TEMPORAL CONSISTENCY FILTER
# Smooths predictions over last N frames — removes noise
# ═══════════════════════════════════════════════════════════════

class TemporalFilter:
    def __init__(self, window=10, threshold=0.7):
        self.window    = window
        self.threshold = threshold
        self.buffer    = deque(maxlen=window)

    def update(self, pose_name, confidence):
        self.buffer.append((pose_name, confidence))

    def get_stable_prediction(self):
        """
        Returns pose only if it appears consistently
        in >= threshold fraction of recent frames.
        """
        if len(self.buffer) < self.window // 2:
            return None, 0.0   # not enough frames yet

        from collections import Counter
        poses  = [p for p, _ in self.buffer]
        counts = Counter(poses)
        top_pose, top_count = counts.most_common(1)[0]
        consistency = top_count / len(self.buffer)

        if consistency >= self.threshold:
            avg_conf = np.mean([
                c for p, c in self.buffer if p == top_pose
            ])
            return top_pose, float(avg_conf)
        return None, 0.0   # inconsistent — don't give feedback yet

# ═══════════════════════════════════════════════════════════════
# CORRECTION TEXT GENERATOR
# Uses SHAP-informed joint order + graph corrections
# ═══════════════════════════════════════════════════════════════

def generate_correction_text(analysis_result, detected_angles):
    """
    Given pose analysis result, generates structured correction feedback.
    Returns dict with visual overlays and text corrections.
    """
    corrections = []

    for failure in analysis_result.get("failures", []):
        joint     = failure["joint"]
        detected  = failure["detected"]
        ideal     = failure["ideal"]
        direction = failure["direction"]
        deviation = failure["deviation"]

        # Human readable joint name
        joint_display = joint.replace("ang_", "").replace("_", " ").title()

        # Specific angle instruction
        if deviation > 30:
            severity = "significantly"
        elif deviation > 15:
            severity = "slightly"
        else:
            severity = "a little"

        angle_hint = (
            f"Your {joint_display} is at {detected:.0f}° "
            f"(target: {ideal:.0f}°). "
            f"Adjust {severity} {'more' if direction == 'more' else 'less'}."
        )

        corrections.append({
            "joint":       joint,
            "display":     joint_display,
            "angle_hint":  angle_hint,
            "coach_tip":   failure["correction"],
            "severity":    "high" if deviation > 30 else
                           "medium" if deviation > 15 else "low"
        })

    return corrections

# ═══════════════════════════════════════════════════════════════
# MAIN FRAME PROCESSOR
# Call this on every webcam frame in Flask
# ═══════════════════════════════════════════════════════════════

def process_frame(
    img,
    target_pose,
    temporal_filter,
    user_level="beginner",
    user_age=25,
    injury_flags=None
):
    """
    Process one webcam frame. Returns full analysis.

    Args:
        img            : BGR numpy array from cv2
        target_pose    : string — the pose user is trying to do
        temporal_filter: TemporalFilter instance (keep across frames)
        user_level     : 'beginner'|'intermediate'|'advanced'
        user_age       : int
        injury_flags   : list of strings

    Returns:
        dict with all results + annotated image
    """
    if injury_flags is None:
        injury_flags = []

    rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = pose_detector.process(rgb)

    output = {
        "pose_detected":   False,
        "predicted_pose":  None,
        "target_pose":     target_pose,
        "confidence":      0.0,
        "stable":          False,
        "score":           0.0,
        "status":          "no_pose",
        "corrections":     [],
        "recommend_pose":  None,
        "recommend_display": None,
        "detected_angles": {},
        "annotated_image": img
    }

    if not result.pose_landmarks:
        return output

    # Draw skeleton on frame
    mp_drawing.draw_landmarks(
        img,
        result.pose_landmarks,
        mp_pose.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(124,106,247), thickness=2, circle_radius=3),
        mp_drawing.DrawingSpec(color=(52,211,153),  thickness=2)
    )

    # Extract features
    try:
        features, detected_angles = extract_features_from_landmarks(
            result.pose_landmarks)
    except Exception:
        output["annotated_image"] = img
        return output

    # Classify pose
    features_scaled = scaler.transform(features.reshape(1, -1))
    probs           = model.predict_proba(features_scaled)[0]
    pred_idx        = int(np.argmax(probs))
    confidence      = float(probs[pred_idx])
    predicted_pose  = encoder.inverse_transform([pred_idx])[0]

    output["pose_detected"]  = True
    output["predicted_pose"] = predicted_pose
    output["confidence"]     = round(confidence, 3)
    output["detected_angles"]= {k: round(v, 1)
                                 for k, v in detected_angles.items()}

    # Update temporal filter
    temporal_filter.update(predicted_pose, confidence)
    stable_pose, stable_conf = temporal_filter.get_stable_prediction()

    if stable_pose is None:
        output["status"] = "stabilising"
        output["annotated_image"] = img
        return output

    output["stable"] = True

    # Import analyse_pose from graph engine
    from step7_pose_intelligence_graph import analyse_pose
    analysis = analyse_pose(
        target_pose,
        detected_angles,
        user_level=user_level,
        user_age=user_age,
        injury_flags=injury_flags
    )

    output["score"]           = analysis["score"]
    output["status"]          = analysis["status"]
    output["recommend_pose"]  = analysis["recommend_pose"]
    output["recommend_display"] = analysis["recommend_display"]

    # Generate correction text only if pose matches target
    if stable_pose == target_pose and confidence >= 0.55:
        output["corrections"] = generate_correction_text(
            analysis, detected_angles)
    elif stable_pose != target_pose:
        output["status"] = "wrong_pose"

    # Draw professional overlay panel
    img = draw_overlay_panel(img, output["corrections"], 
                            analysis["score"], 
                            analysis["display_name"])

    output["annotated_image"] = img
    return output


# ═══════════════════════════════════════════════════════════════
# VISUAL OVERLAY ENGINE
# Draws corrections with high visibility panels
# ═══════════════════════════════════════════════════════════════

def draw_overlay_panel(img, corrections, score, display_name):
    """
    Draws a professional overlay panel with score and corrections.
    Positioned for full visibility without scrolling.
    """
    h, w = img.shape[:2]
    
    # Define color scheme (high visibility)
    color_excellent = (0, 255, 0)      # Green - score >= 90
    color_good      = (0, 255, 255)    # Cyan - score >= 70
    color_fair      = (0, 165, 255)    # Orange - score >= 50
    color_poor      = (0, 0, 255)      # Red - score < 50
    
    # Score color and status
    if score >= 90:
        score_color = color_excellent
        status_text = "⭐ EXCELLENT"
    elif score >= 70:
        score_color = color_good
        status_text = "✓ GOOD"
    elif score >= 50:
        score_color = color_fair
        status_text = "△ NEEDS WORK"
    else:
        score_color = color_poor
        status_text = "✗ INCORRECT"
    
    # Top panel - Score and Pose Name (high contrast)
    panel_height = 100
    cv2.rectangle(img, (0, 0), (w, panel_height), (0, 0, 0), -1)  # Black background
    cv2.rectangle(img, (0, 0), (w, panel_height), score_color, 4)  # Bold colored border
    
    # Pose name (left side)
    cv2.putText(img, display_name, (30, 50),
                cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 3)
    
    # Score display (right side)
    score_text = f"{score:.0f}%  {status_text}"
    score_size = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_DUPLEX, 1.3, 3)[0]
    cv2.putText(img, score_text, (w - score_size[0] - 30, 50),
                cv2.FONT_HERSHEY_DUPLEX, 1.3, score_color, 3)
    
    # Correction panel - Bottom section
    if corrections:
        # Calculate panel height based on number of corrections
        line_height = 50
        max_corrections = 4  # Show max 4 corrections to fit screen
        num_to_show = min(len(corrections), max_corrections)
        correction_panel_height = 60 + (num_to_show * line_height)
        
        panel_start_y = h - correction_panel_height
        
        # Dark background for corrections
        cv2.rectangle(img, (0, panel_start_y), (w, h), (10, 10, 40), -1)
        cv2.rectangle(img, (0, panel_start_y), (w, h), (255, 255, 0), 4)  # Yellow border (high visibility)
        
        # Title
        cv2.putText(img, "ADJUSTMENTS NEEDED:", (30, panel_start_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 0), 3)
        
        # Draw each correction with icons and colors
        for idx, correction in enumerate(corrections[:max_corrections]):
            y_pos = panel_start_y + 50 + (idx * line_height)
            
            # Severity color and icon
            if correction["severity"] == "high":
                sev_color = (0, 0, 255)      # Red for high severity
                sev_icon = "⚠ HIGH:"
            elif correction["severity"] == "medium":
                sev_color = (0, 165, 255)    # Orange for medium
                sev_icon = "△ MED:"
            else:
                sev_color = (0, 255, 255)    # Cyan for low
                sev_icon = "• LOW:"
            
            # Severity + joint name
            joint_text = f"{sev_icon} {correction['display'].upper()}"
            cv2.putText(img, joint_text, (30, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, sev_color, 2)
            
            # Angle hint (truncated for space)
            angle_text = correction["angle_hint"][:58] + ("..." if len(correction["angle_hint"]) > 58 else "")
            cv2.putText(img, angle_text, (320, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
    
    return img


# ═══════════════════════════════════════════════════════════════
# QUICK STANDALONE TEST (runs only when called directly)
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🧪 Testing joint deviation engine on webcam...")
    print("   Press Q to quit\n")

    tf  = TemporalFilter(window=10, threshold=0.7)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ No webcam found. Testing with static angles instead.")

        # Static test
        from step7_pose_intelligence_graph import analyse_pose
        test = analyse_pose(
            "tree_pose",
            {"ang_right_knee": 42, "ang_left_knee": 172,
             "ang_right_shoulder": 118, "ang_left_shoulder": 120},
            user_level="beginner", user_age=22
        )
        print(f"  Score      : {test['score']}%")
        print(f"  Status     : {test['status']}")
        print(f"  Corrections: {len(test['corrections'])}")
        for c in test["corrections"]:
            print(f"    → {c}")
        print("\n✅ Engine ready to integrate into Flask!")

    else:
        TARGET = "tree_pose"
        print(f"   Target pose: {TARGET}")
        print("   Hold the pose and watch the score appear on screen")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            result = process_frame(
                frame, TARGET, tf,
                user_level="beginner", user_age=22
            )

            cv2.imshow("YogaPathshala+ — Joint Deviation Engine", result["annotated_image"])

            if result["stable"] and result["corrections"]:
                print(f"\r  Score: {result['score']}%  |  "
                      f"Fix: {result['corrections'][0]['angle_hint'][:50]}",
                      end="", flush=True)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ Engine test complete!")

    print("\n▶️  Next: give step9_groq_coach.py to your friend")
    print("   You focus on: integrating this into app.py")