# mastery_tracker.py
# Standalone module — import this in app.py when ready
# Requires: sessions table has pose_name and score columns
# Requires: users table has id column

import sqlite3
import json
from datetime import datetime

DB_PATH = "yogapathshala.db"

ALL_POSES = [
    "mountain_pose", "childs_pose", "cat_cow",
    "cobra_pose", "chair_pose", "bridge_pose", "downward_dog",
    "tree_pose", "warrior_1", "warrior_2", "triangle_pose",
    "plank_pose", "seated_forward_bend",
    "ardha_chandrasana"
]

POSE_DISPLAY_NAMES = {
    "mountain_pose":        "Mountain Pose (Tadasana)",
    "childs_pose":          "Child's Pose (Balasana)",
    "cat_cow":              "Cat-Cow (Marjaryasana)",
    "cobra_pose":           "Cobra Pose (Bhujangasana)",
    "chair_pose":           "Chair Pose (Utkatasana)",
    "bridge_pose":          "Bridge Pose (Setu Bandhasana)",
    "downward_dog":         "Downward Dog",
    "tree_pose":            "Tree Pose (Vrikshasana)",
    "warrior_1":            "Warrior I",
    "warrior_2":            "Warrior II",
    "triangle_pose":        "Triangle Pose (Trikonasana)",
    "plank_pose":           "Plank Pose",
    "seated_forward_bend":  "Seated Forward Bend",
    "ardha_chandrasana":    "Half Moon Pose"
}

POSE_TIERS = {
    "mountain_pose": 1, "childs_pose": 1, "cat_cow": 1,
    "cobra_pose": 2, "chair_pose": 2,
    "bridge_pose": 2, "downward_dog": 2,
    "tree_pose": 3, "warrior_1": 3, "warrior_2": 3,
    "triangle_pose": 3, "plank_pose": 3,
    "seated_forward_bend": 3,
    "ardha_chandrasana": 4
}

POSE_PREREQUISITES = {
    "mountain_pose":       [],
    "childs_pose":         [],
    "cat_cow":             [],
    "cobra_pose":          ["childs_pose", "cat_cow"],
    "chair_pose":          ["mountain_pose"],
    "bridge_pose":         ["cobra_pose"],
    "downward_dog":        ["cat_cow", "cobra_pose"],
    "tree_pose":           ["mountain_pose"],
    "warrior_1":           ["chair_pose", "mountain_pose"],
    "warrior_2":           ["warrior_1"],
    "triangle_pose":       ["downward_dog", "warrior_2"],
    "plank_pose":          ["chair_pose", "downward_dog"],
    "seated_forward_bend": ["downward_dog", "bridge_pose"],
    "ardha_chandrasana":   ["warrior_2", "tree_pose", "triangle_pose"]
}

POSE_PROGRESSION = {
    "mountain_pose":       ["tree_pose", "warrior_1", "chair_pose"],
    "childs_pose":         ["cat_cow", "cobra_pose"],
    "cat_cow":             ["cobra_pose", "downward_dog"],
    "cobra_pose":          ["bridge_pose", "downward_dog"],
    "chair_pose":          ["warrior_1", "plank_pose"],
    "bridge_pose":         ["seated_forward_bend"],
    "downward_dog":        ["triangle_pose", "plank_pose"],
    "tree_pose":           ["ardha_chandrasana"],
    "warrior_1":           ["warrior_2"],
    "warrior_2":           ["triangle_pose", "ardha_chandrasana"],
    "triangle_pose":       ["ardha_chandrasana"],
    "plank_pose":          [],
    "seated_forward_bend": [],
    "ardha_chandrasana":   []
}

MASTERY_THRESHOLD = 80.0
SESSION_WINDOW    = 10

# ═══════════════════════════════════════════════════════════════
# DATABASE SETUP
# ═══════════════════════════════════════════════════════════════

def init_mastery_table():
    """
    Creates the mastery table if it doesn't exist.
    Call this once at app startup alongside init_db().
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS mastery (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id      INTEGER NOT NULL,
            pose_name    TEXT    NOT NULL,
            mastery_score REAL   DEFAULT 0.0,
            is_mastered  INTEGER DEFAULT 0,
            sessions_count INTEGER DEFAULT 0,
            last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(user_id, pose_name)
        )
    """)
    conn.commit()
    conn.close()
    print("✅ Mastery table ready")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# ═══════════════════════════════════════════════════════════════
# CORE MASTERY FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def update_mastery(user_id, pose_name):
    """
    Called after every session ends.
    Reads last SESSION_WINDOW sessions for this user+pose,
    computes average score, updates mastery table.

    Returns:
        dict with mastery_score, is_mastered, newly_mastered
    """
    conn = get_db()
    c    = conn.cursor()

    # Get last 10 sessions for this pose
    c.execute("""
        SELECT score FROM sessions
        WHERE user_id = ? AND pose_name = ?
        ORDER BY date_completed DESC
        LIMIT ?
    """, (user_id, pose_name, SESSION_WINDOW))

    rows = c.fetchall()

    if not rows:
        conn.close()
        return {
            "mastery_score":  0.0,
            "is_mastered":    False,
            "newly_mastered": False,
            "sessions_count": 0
        }

    scores         = [r["score"] for r in rows]
    mastery_score  = round(sum(scores) / len(scores), 1)
    is_mastered    = mastery_score >= MASTERY_THRESHOLD
    sessions_count = len(scores)

    # Check if it was already mastered before this update
    c.execute("""
        SELECT is_mastered FROM mastery
        WHERE user_id = ? AND pose_name = ?
    """, (user_id, pose_name))
    existing = c.fetchone()
    was_mastered   = bool(existing["is_mastered"]) if existing else False
    newly_mastered = is_mastered and not was_mastered

    # Upsert mastery record
    c.execute("""
        INSERT INTO mastery
            (user_id, pose_name, mastery_score,
             is_mastered, sessions_count, last_updated)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id, pose_name) DO UPDATE SET
            mastery_score  = excluded.mastery_score,
            is_mastered    = excluded.is_mastered,
            sessions_count = excluded.sessions_count,
            last_updated   = excluded.last_updated
    """, (
        user_id, pose_name,
        mastery_score, int(is_mastered),
        sessions_count,
        datetime.now().isoformat()
    ))

    conn.commit()
    conn.close()

    return {
        "mastery_score":  mastery_score,
        "is_mastered":    is_mastered,
        "newly_mastered": newly_mastered,
        "sessions_count": sessions_count
    }


def get_all_mastery(user_id):
    """
    Returns mastery status for all 14 poses for a given user.
    Used by the dashboard to render the pose grid.

    Returns:
        list of dicts, one per pose, sorted by tier then name
    """
    conn = get_db()
    c    = conn.cursor()

    c.execute("""
        SELECT pose_name, mastery_score, is_mastered,
               sessions_count, last_updated
        FROM mastery
        WHERE user_id = ?
    """, (user_id,))

    rows = {r["pose_name"]: r for r in c.fetchall()}
    conn.close()

    result = []
    for pose in ALL_POSES:
        row = rows.get(pose)

        # Check if pose is unlocked
        # A pose is unlocked if all prerequisites are mastered
        prerequisites = POSE_PREREQUISITES[pose]
        if not prerequisites:
            unlocked = True
        else:
            unlocked = all(
                rows.get(p) and rows[p]["is_mastered"]
                for p in prerequisites
            )

        if row:
            status = "mastered"   if row["is_mastered"] else \
                     "in_progress" if row["sessions_count"] > 0 else \
                     "not_attempted"
            result.append({
                "pose_name":      pose,
                "display_name":   POSE_DISPLAY_NAMES[pose],
                "tier":           POSE_TIERS[pose],
                "mastery_score":  row["mastery_score"],
                "is_mastered":    bool(row["is_mastered"]),
                "sessions_count": row["sessions_count"],
                "last_updated":   row["last_updated"],
                "status":         status,
                "unlocked":       unlocked,
                "prerequisites":  [POSE_DISPLAY_NAMES[p]
                                   for p in prerequisites],
                "progression_to": [POSE_DISPLAY_NAMES[p]
                                   for p in POSE_PROGRESSION[pose]]
            })
        else:
            result.append({
                "pose_name":      pose,
                "display_name":   POSE_DISPLAY_NAMES[pose],
                "tier":           POSE_TIERS[pose],
                "mastery_score":  0.0,
                "is_mastered":    False,
                "sessions_count": 0,
                "last_updated":   None,
                "status":         "not_attempted",
                "unlocked":       unlocked,
                "prerequisites":  [POSE_DISPLAY_NAMES[p]
                                   for p in prerequisites],
                "progression_to": [POSE_DISPLAY_NAMES[p]
                                   for p in POSE_PROGRESSION[pose]]
            })

    return sorted(result, key=lambda x: (x["tier"], x["pose_name"]))


def get_pose_history(user_id, pose_name, limit=10):
    """
    Returns last N session scores for one pose.
    Used by session report page for the history chart.

    Returns:
        list of dicts with score, date_completed
    """
    conn = get_db()
    c    = conn.cursor()
    c.execute("""
        SELECT score, date_completed
        FROM sessions
        WHERE user_id = ? AND pose_name = ?
        ORDER BY date_completed DESC
        LIMIT ?
    """, (user_id, pose_name, limit))
    rows = c.fetchall()
    conn.close()

    return [
        {
            "score":          round(r["score"], 1),
            "date_completed": r["date_completed"]
        }
        for r in reversed(rows)
    ]


def get_recommended_next_pose(user_id):
    """
    Suggests the best next pose for the user to practice.
    Logic: find the easiest unlocked, unmastered pose.
    Used on the dashboard as a daily recommendation.

    Returns:
        dict with pose info or None
    """
    all_mastery = get_all_mastery(user_id)

    # Find unlocked, unmastered poses sorted by tier
    candidates = [
        p for p in all_mastery
        if p["unlocked"] and not p["is_mastered"]
    ]

    if not candidates:
        return None   # all poses mastered

    # Prefer in-progress over not-attempted
    in_progress = [p for p in candidates
                   if p["status"] == "in_progress"]
    if in_progress:
        return in_progress[0]

    return candidates[0]


def get_mastery_summary(user_id):
    """
    Returns high-level mastery stats for dashboard header.

    Returns:
        dict with total_mastered, total_poses,
              current_tier, completion_pct
    """
    all_mastery    = get_all_mastery(user_id)
    total_mastered = sum(1 for p in all_mastery if p["is_mastered"])
    total_poses    = len(all_mastery)

    # Current tier = highest tier with at least one mastered pose
    mastered_tiers = [p["tier"] for p in all_mastery
                      if p["is_mastered"]]
    current_tier   = max(mastered_tiers) if mastered_tiers else 1
    completion_pct = round(total_mastered / total_poses * 100, 1)

    return {
        "total_mastered": total_mastered,
        "total_poses":    total_poses,
        "current_tier":   current_tier,
        "completion_pct": completion_pct
    }

# ═══════════════════════════════════════════════════════════════
# INTEGRATION GUIDE FOR APP.PY
# Copy these comments into app.py as a guide
# ═══════════════════════════════════════════════════════════════

INTEGRATION_GUIDE = """
# ── ADD TO TOP OF app.py ────────────────────────────────────
from mastery_tracker import (
    init_mastery_table,
    update_mastery,
    get_all_mastery,
    get_pose_history,
    get_recommended_next_pose,
    get_mastery_summary
)

# ── ADD INSIDE init_db() IN app.py ──────────────────────────
init_mastery_table()

# ── ADD INSIDE /end_session ROUTE ───────────────────────────
mastery_result = update_mastery(user_id, pose_name)
# mastery_result contains:
#   mastery_score, is_mastered,
#   newly_mastered, sessions_count
# Pass newly_mastered to frontend to show
# congratulations message if True

# ── ADD INSIDE /dashboard ROUTE ─────────────────────────────
mastery_data    = get_all_mastery(user_id)
mastery_summary = get_mastery_summary(user_id)
next_pose       = get_recommended_next_pose(user_id)
# Pass all three to dashboard.html template

# ── ADD INSIDE /session_report ROUTE ────────────────────────
pose_history = get_pose_history(user_id, pose_name, limit=5)
# Pass to template for Chart.js history bar chart
"""

# ═══════════════════════════════════════════════════════════════
# STANDALONE TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🧪 Testing mastery tracker standalone...")

    init_mastery_table()

    # Simulate sessions for user_id=1 tree_pose
    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()

    # Make sure sessions table has pose_name + score columns
    try:
        c.execute("ALTER TABLE sessions ADD COLUMN pose_name TEXT DEFAULT ''")
    except: pass
    try:
        c.execute("ALTER TABLE sessions ADD COLUMN score REAL DEFAULT 0")
    except: pass

    # Insert 5 fake sessions
    test_scores = [65.0, 72.0, 78.0, 85.0, 90.0]
    for score in test_scores:
        c.execute("""
            INSERT INTO sessions (user_id, accuracy, streak,
                                  level, pose_name, score)
            VALUES (1, ?, 1, 'intermediate', 'tree_pose', ?)
        """, (score, score))
    conn.commit()
    conn.close()

    # Test update_mastery
    result = update_mastery(1, "tree_pose")
    print(f"\n📊 Mastery result for tree_pose:")
    print(f"   Score:          {result['mastery_score']}%")
    print(f"   Mastered:       {result['is_mastered']}")
    print(f"   Newly mastered: {result['newly_mastered']}")
    print(f"   Sessions:       {result['sessions_count']}")

    # Test get_all_mastery
    all_m = get_all_mastery(1)
    print(f"\n📋 All 14 poses mastery status:")
    for p in all_m:
        icon = "✅" if p["is_mastered"] else \
               "🔄" if p["status"] == "in_progress" else \
               "🔒" if not p["unlocked"] else "⬜"
        print(f"   {icon} {p['display_name']:<35} "
              f"{p['mastery_score']:>5.1f}%  "
              f"Tier {p['tier']}")

    # Test get_recommended_next_pose
    next_p = get_recommended_next_pose(1)
    if next_p:
        print(f"\n💡 Recommended next: {next_p['display_name']}")

    # Test summary
    summary = get_mastery_summary(1)
    print(f"\n🏆 Summary:")
    print(f"   Mastered:   {summary['total_mastered']}"
          f"/{summary['total_poses']} poses")
    print(f"   Completion: {summary['completion_pct']}%")
    print(f"   Tier:       {summary['current_tier']}")

    print("\n✅ Mastery tracker ready!")
    print("   When app.py is ready, follow INTEGRATION_GUIDE above")