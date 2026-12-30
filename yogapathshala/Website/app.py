# app.py — YogaPathshala+ Complete Flask Application

from flask import Flask, render_template, request, redirect, session, jsonify
import sqlite3
import cv2
import os
import sys
import numpy as np
import mediapipe as mp
import joblib
import base64
import json
from datetime import datetime

# Add parent directories to Python path to import modules from root
# app.py is at yogapathshala/Website/, modules are at yogapathshala/../
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ══════════════════════════════════════════════════════════════
# IMPORT NEW MODULES
# ══════════════════════════════════════════════════════════════
from step8_joint_deviation_engine import process_frame, TemporalFilter
from step7_pose_intelligence_graph import analyse_pose, POSE_GRAPH
from mastery_tracker import (
    init_mastery_table,
    update_mastery,
    get_all_mastery,
    get_pose_history,
    get_recommended_next_pose,
    get_mastery_summary
)

# Groq coach — import with fallback if friend hasn't finished yet
try:
    from groq_coach import get_coaching_message, get_success_message
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    print("⚠️  groq_coach.py not found — using fallback coaching messages")

# ══════════════════════════════════════════════════════════════
# LOAD MODELS AT STARTUP — only once
# ══════════════════════════════════════════════════════════════
print("📂 Loading models at startup...")

# Get the parent directory where models are located
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    STACKED_MODEL  = joblib.load(os.path.join(SCRIPT_DIR, "yoga_stacked_model.pkl"))
    LABEL_ENCODER  = joblib.load(os.path.join(SCRIPT_DIR, "yoga_label_encoder.pkl"))
    SCALER         = joblib.load(os.path.join(SCRIPT_DIR, "yoga_scaler.pkl"))
    print("✅ All models loaded successfully")
except Exception as e:
    print(f"❌ Model loading failed: {e}")
    STACKED_MODEL = LABEL_ENCODER = SCALER = None

# Keep one TemporalFilter per user session
# Key: session user name, Value: TemporalFilter instance
temporal_filters = {}

# ══════════════════════════════════════════════════════════════
# FLASK APP SETUP
# ══════════════════════════════════════════════════════════════
app = Flask(__name__)
app.secret_key = "yoga_secret_2025"

# ══════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════
def get_db_connection():
    conn = sqlite3.connect("yogapathshala.db")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    c = conn.cursor()

    # Original users table
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            name          TEXT,
            email         TEXT UNIQUE,
            password      TEXT,
            role          TEXT,
            age           INTEGER DEFAULT 25,
            fitness_level TEXT    DEFAULT 'beginner',
            injury_flags  TEXT    DEFAULT ''
        )
    """)

    # Add new columns to users if they don't exist yet
    for col, defn in [
        ("age",           "INTEGER DEFAULT 25"),
        ("fitness_level", "TEXT DEFAULT 'beginner'"),
        ("injury_flags",  "TEXT DEFAULT ''")
    ]:
        try:
            c.execute(f"ALTER TABLE users ADD COLUMN {col} {defn}")
        except Exception:
            pass

    # Updated sessions table
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id                INTEGER   PRIMARY KEY AUTOINCREMENT,
            user_id           INTEGER,
            accuracy          REAL,
            streak            INTEGER,
            level             TEXT,
            pose_name         TEXT      DEFAULT '',
            score             REAL      DEFAULT 0,
            corrections_given TEXT      DEFAULT '[]',
            recommended_pose  TEXT      DEFAULT '',
            coaching_message  TEXT      DEFAULT '',
            date_completed    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Add new columns to sessions if they don't exist yet
    for col, defn in [
        ("pose_name",         "TEXT DEFAULT ''"),
        ("score",             "REAL DEFAULT 0"),
        ("corrections_given", "TEXT DEFAULT '[]'"),
        ("recommended_pose",  "TEXT DEFAULT ''"),
        ("coaching_message",  "TEXT DEFAULT ''")
    ]:
        try:
            c.execute(f"ALTER TABLE sessions ADD COLUMN {col} {defn}")
        except Exception:
            pass

    conn.commit()
    conn.close()

    # Task 5 — initialise mastery table
    init_mastery_table()
    print("✅ Database ready")

# ══════════════════════════════════════════════════════════════
# HELPER — get user_id from session
# ══════════════════════════════════════════════════════════════
def get_current_user_id():
    conn = get_db_connection()
    c    = conn.cursor()
    c.execute("SELECT id FROM users WHERE name=?", (session["user"],))
    row  = c.fetchone()
    conn.close()
    return row["id"] if row else None

# ══════════════════════════════════════════════════════════════
# EXISTING ROUTES — unchanged
# ══════════════════════════════════════════════════════════════

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/features")
def features():
    return render_template("features.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/logout")
def logout():
    user = session.get("user")
    if user and user in temporal_filters:
        del temporal_filters[user]
    session.clear()
    return redirect("/")

# ══════════════════════════════════════════════════════════════
# REGISTER — updated to save new profile fields
# ══════════════════════════════════════════════════════════════
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    name          = request.form["name"]
    email         = request.form["email"]
    password      = request.form["password"]
    role          = request.form["role"]
    age           = int(request.form.get("age", 25))
    fitness_level = request.form.get("fitness_level", "beginner")
    injury_flags  = request.form.getlist("injury_flags")
    injury_str    = ",".join(injury_flags)

    conn = get_db_connection()
    c    = conn.cursor()
    try:
        c.execute("""
            INSERT INTO users 
            (name, email, password, role, age, fitness_level, injury_flags)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (name, email, password, role, age, fitness_level, injury_str))
        conn.commit()
    except Exception as e:
        conn.close()
        return f"Error or user already exists: {str(e)}"
    conn.close()
    return redirect("/login")

# ══════════════════════════════════════════════════════════════
# LOGIN — updated to store profile in session
# ══════════════════════════════════════════════════════════════
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email    = request.form["email"]
        password = request.form["password"]
        role     = request.form["role"]

        conn = get_db_connection()
        c    = conn.cursor()
        c.execute("""
            SELECT * FROM users
            WHERE email=? AND password=? AND role=?
        """, (email, password, role))
        user = c.fetchone()
        conn.close()

        if user:
            session["user"]          = user["name"]
            session["role"]          = user["role"]
            session["age"]           = user["age"] or 25
            session["fitness_level"] = user["fitness_level"] or "beginner"
            session["injury_flags"]  = (user["injury_flags"] or "").split(",")

            if role == "admin":
                return redirect("/admin")
            else:
                return redirect("/dashboard")

        return "Invalid Credentials"

    return render_template("login.html")

# ══════════════════════════════════════════════════════════════
# DASHBOARD — updated with mastery data
# ══════════════════════════════════════════════════════════════
@app.route("/dashboard")
def dashboard():
    if "user" not in session or session["role"] != "user":
        return redirect("/login")

    user_id = get_current_user_id()
    conn    = get_db_connection()
    c       = conn.cursor()

    c.execute("SELECT COUNT(*) FROM sessions WHERE user_id=?", (user_id,))
    total_sessions = c.fetchone()[0]

    c.execute("SELECT AVG(accuracy) FROM sessions WHERE user_id=?", (user_id,))
    avg_accuracy = c.fetchone()[0] or 0

    c.execute("""
        SELECT COUNT(DISTINCT DATE(date_completed)) as streak_days
        FROM sessions
        WHERE user_id=?
        AND date_completed >= DATE('now', '-30 days')
    """, (user_id,))
    streak = c.fetchone()[0] or 0
    conn.close()

    # Task 5 — mastery data
    mastery_data    = get_all_mastery(user_id)
    mastery_summary = get_mastery_summary(user_id)
    next_pose       = get_recommended_next_pose(user_id)

    return render_template("dashboard.html",
        name            = session["user"],
        sessions        = total_sessions,
        accuracy        = round(avg_accuracy, 1),
        streak          = streak,
        mastery_data    = mastery_data,
        mastery_summary = mastery_summary,
        next_pose       = next_pose
    )

# ══════════════════════════════════════════════════════════════
# ADMIN — unchanged from original
# ══════════════════════════════════════════════════════════════
@app.route("/admin")
def admin():
    if "user" not in session or session["role"] != "admin":
        return redirect("/login")

    conn = get_db_connection()
    c    = conn.cursor()

    c.execute("SELECT COUNT(*) FROM users WHERE role='user'")
    total_users = c.fetchone()[0]

    c.execute("SELECT COUNT(DISTINCT user_id) FROM sessions")
    active_users = c.fetchone()[0]

    c.execute("""
        SELECT u.name,
               COUNT(s.id)            as sessions,
               ROUND(AVG(s.accuracy), 1) as accuracy,
               MAX(s.date_completed)  as last_activity
        FROM users u
        LEFT JOIN sessions s ON u.id = s.user_id
        WHERE u.role = 'user'
        GROUP BY u.id, u.name
        ORDER BY sessions DESC
    """)
    user_stats = []
    for row in c.fetchall():
        user_stats.append({
            "name":          row[0],
            "sessions":      row[1] or 0,
            "accuracy":      row[2] or 0,
            "last_activity": row[3] or "Never"
        })
    conn.close()

    return render_template("admin.html",
        name         = session["user"],
        total_users  = total_users,
        active_users = active_users,
        user_stats   = user_stats
    )

# ══════════════════════════════════════════════════════════════
# PRACTICE — updated with all 14 poses
# ══════════════════════════════════════════════════════════════
@app.route("/practice/<pose_name>")
def practice(pose_name):
    if "user" not in session:
        return redirect("/login")

    # Allow direct pose name from dashboard mastery grid
    valid_poses = [
        "mountain_pose", "childs_pose", "cat_cow",
        "cobra_pose", "chair_pose", "bridge_pose", "downward_dog",
        "tree_pose", "warrior_1", "warrior_2", "triangle_pose",
        "plank_pose", "seated_forward_bend", "ardha_chandrasana"
    ]

    if pose_name not in valid_poses:
        return redirect("/dashboard")

    # Get display name from pose graph
    pose_data    = POSE_GRAPH.get(pose_name, {})
    display_name = pose_data.get("display_name", pose_name.replace("_", " ").title())
    difficulty   = pose_data.get("difficulty", 1)

    # Initialise temporal filter for this user if needed
    user = session["user"]
    if user not in temporal_filters:
        temporal_filters[user] = TemporalFilter(window=10, threshold=0.7)

    return render_template("practice.html",
        pose_name    = pose_name,
        display_name = display_name,
        difficulty   = difficulty,
        poses        = [pose_name],
        total_poses  = 1
    )

# Keep old level-based route working for backward compatibility
@app.route("/practice_level/<level>")
def practice_level(level):
    if "user" not in session:
        return redirect("/login")
    poses_config = {
        "easy":      ["mountain_pose", "tree_pose"],
        "medium":    ["triangle_pose", "downward_dog"],
        "difficult": ["warrior_2", "ardha_chandrasana"]
    }
    if level not in poses_config:
        return redirect("/dashboard")
    poses = poses_config[level]
    return render_template("practice.html",
        poses       = poses,
        level       = level,
        total_poses = len(poses)
    )

# ══════════════════════════════════════════════════════════════
# DETECT POSE — updated to use new engine
# ══════════════════════════════════════════════════════════════
@app.route("/detect_pose", methods=["POST"])
def detect_pose():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401

    if STACKED_MODEL is None:
        return jsonify({"error": "Models not loaded"}), 500

    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image data"}), 400

    target_pose = data.get("target_pose", "mountain_pose")

    try:
        # Decode image
        header, encoded = data["image"].split(",", 1)
        img_data = base64.b64decode(encoded)
        nparr    = np.frombuffer(img_data, np.uint8)
        img      = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Get user profile from session
        user_level   = session.get("fitness_level", "beginner")
        user_age     = session.get("age", 25)
        injury_flags = session.get("injury_flags", [])
        if isinstance(injury_flags, str):
            injury_flags = injury_flags.split(",") if injury_flags else []

        # Get or create temporal filter for this user
        user = session["user"]
        if user not in temporal_filters:
            temporal_filters[user] = TemporalFilter(window=10, threshold=0.7)
        tf = temporal_filters[user]

        # Process frame using new engine
        result = process_frame(
            img         = img,
            target_pose = target_pose,
            temporal_filter = tf,
            user_level  = user_level,
            user_age    = user_age,
            injury_flags= injury_flags
        )

        # Encode annotated image
        _, buffer    = cv2.imencode(".jpg", result["annotated_image"])
        encoded_img  = base64.b64encode(buffer).decode("utf-8")

        return jsonify({
            "pose":             result["predicted_pose"],
            "confidence":       result["confidence"],
            "correct":          result["status"] == "pass",
            "score":            result["score"],
            "status":           result["status"],
            "stable":           result["stable"],
            "corrections":      result["corrections"],
            "recommend_pose":   result["recommend_pose"],
            "recommend_display":result["recommend_display"],
            "detected_angles":  result["detected_angles"],
            "annotated_image":  "data:image/jpeg;base64," + encoded_img
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ══════════════════════════════════════════════════════════════
# END SESSION — new route
# ══════════════════════════════════════════════════════════════
@app.route("/end_session", methods=["POST"])
def end_session():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401

    data = request.get_json()
    if not data:
        return jsonify({"error": "No session data"}), 400

    try:
        user_id          = get_current_user_id()
        pose_name        = data.get("pose_name", "")
        final_score      = float(data.get("score", 0))
        corrections_list = data.get("corrections", [])
        recommended_pose = data.get("recommended_pose", "")

        # Get user profile
        user_level   = session.get("fitness_level", "beginner")
        user_age     = session.get("age", 25)
        injury_flags = session.get("injury_flags", [])
        if isinstance(injury_flags, str):
            injury_flags = [injury_flags] if injury_flags else []

        # Generate coaching message
        if GROQ_AVAILABLE:
            if final_score >= 100:
                pose_data      = POSE_GRAPH.get(pose_name, {})
                progression    = pose_data.get("progression_to", [])
                coaching_msg   = get_success_message(
                    pose_name        = pose_name,
                    progression_poses= progression,
                    user_level       = user_level
                )
            else:
                coaching_msg = get_coaching_message(
                    pose_name          = pose_name,
                    failures_list      = corrections_list,
                    user_level         = user_level,
                    recommend_pose_name= recommended_pose,
                    user_age           = user_age,
                    injury_flags       = injury_flags
                )
        else:
            # Fallback if groq_coach.py not ready yet
            if corrections_list:
                first = corrections_list[0]
                coaching_msg = first.get("coach_tip",
                    f"Keep practising {pose_name.replace('_',' ').title()}!")
            else:
                coaching_msg = f"Great effort on {pose_name.replace('_',' ').title()}!"

        # Save session to database
        conn = get_db_connection()
        c    = conn.cursor()
        c.execute("""
            INSERT INTO sessions
            (user_id, accuracy, streak, level,
             pose_name, score, corrections_given,
             recommended_pose, coaching_message)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            final_score,
            data.get("streak", 0),
            data.get("level", "intermediate"),
            pose_name,
            final_score,
            json.dumps(corrections_list),
            recommended_pose,
            coaching_msg
        ))
        conn.commit()
        conn.close()

        # Task 5 — update mastery after session saved
        mastery_result = update_mastery(user_id, pose_name)

        # Reset temporal filter for next session
        user = session["user"]
        if user in temporal_filters:
            del temporal_filters[user]

        return jsonify({
            "success":          True,
            "coaching_message": coaching_msg,
            "mastery_score":    mastery_result["mastery_score"],
            "is_mastered":      mastery_result["is_mastered"],
            "newly_mastered":   mastery_result["newly_mastered"],
            "pose_name":        pose_name,
            "score":            final_score
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ══════════════════════════════════════════════════════════════
# SESSION REPORT — new route
# ══════════════════════════════════════════════════════════════
@app.route("/session_report")
def session_report():
    if "user" not in session:
        return redirect("/login")

    user_id    = get_current_user_id()
    pose_name  = request.args.get("pose", "mountain_pose")

    # Get last session data for this pose
    conn = get_db_connection()
    c    = conn.cursor()
    c.execute("""
        SELECT pose_name, score, corrections_given,
               recommended_pose, coaching_message, date_completed
        FROM sessions
        WHERE user_id=? AND pose_name=?
        ORDER BY date_completed DESC
        LIMIT 1
    """, (user_id, pose_name))
    last_session = c.fetchone()
    conn.close()

    if not last_session:
        return redirect("/dashboard")

    # Parse corrections
    try:
        corrections = json.loads(last_session["corrections_given"])
    except Exception:
        corrections = []

    # Get pose history for chart
    pose_history = get_pose_history(user_id, pose_name, limit=5)

    # Get progression info
    pose_data    = POSE_GRAPH.get(pose_name, {})
    progression  = pose_data.get("progression_to", [])
    next_poses   = [
        {"pose_name": p,
         "display_name": POSE_GRAPH.get(p, {}).get(
             "display_name", p.replace("_"," ").title())}
        for p in progression[:2]
    ]

    return render_template("session_report.html",
        pose_name        = pose_name,
        display_name     = pose_data.get("display_name",
                           pose_name.replace("_"," ").title()),
        score            = last_session["score"],
        corrections      = corrections[:3],
        coaching_message = last_session["coaching_message"],
        recommended_pose = last_session["recommended_pose"],
        recommended_display = POSE_GRAPH.get(
            last_session["recommended_pose"], {}
        ).get("display_name", ""),
        pose_history     = pose_history,
        next_poses       = next_poses,
        date_completed   = last_session["date_completed"]
    )

# ══════════════════════════════════════════════════════════════
# KEEP OLD SAVE SESSION ROUTE — backward compatibility
# ══════════════════════════════════════════════════════════════
@app.route("/save_session", methods=["POST"])
def save_session():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401

    data = request.get_json()
    if not data:
        return jsonify({"error": "No session data"}), 400

    try:
        user_id = get_current_user_id()
        conn    = get_db_connection()
        c       = conn.cursor()
        c.execute("""
            INSERT INTO sessions
            (user_id, accuracy, streak, level)
            VALUES (?, ?, ?, ?)
        """, (user_id,
              data.get("accuracy", 0),
              data.get("streak", 0),
              data.get("level", "easy")))
        conn.commit()
        conn.close()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ══════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    init_db()
    app.run(debug=True)