"""SQLite persistence for detected events and human review."""

import sqlite3
import json
from pathlib import Path


def connect(db_path="data/scenelens.db"):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)

    # Pending is the starting state until a reviewer makes a decision.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_name TEXT NOT NULL,
            frame_number INTEGER,
            timestamp_seconds REAL,
            payload TEXT NOT NULL,
            review_status TEXT DEFAULT 'pending',
            reviewer_note TEXT DEFAULT ''
        )
    """)
    conn.commit()
    return conn


def save_event(conn, video_name, frame_number, timestamp_seconds, event):
    # Keep event fields flexible by serializing their payload as JSON.
    conn.execute(
        "INSERT INTO events(video_name, frame_number, timestamp_seconds, payload) VALUES (?, ?, ?, ?)",
        (video_name, frame_number, timestamp_seconds, json.dumps(event)),
    )
    conn.commit()


def fetch_events(conn):
    rows = conn.execute(
        "SELECT id, video_name, frame_number, timestamp_seconds, payload, review_status, reviewer_note FROM events ORDER BY id DESC"
    ).fetchall()
    return rows


def review_event(conn, event_id, status, note=""):
    if status not in {"approved", "rejected", "uncertain"}:
        raise ValueError("Invalid review status")
    conn.execute(
        "UPDATE events SET review_status=?, reviewer_note=? WHERE id=?",
        (status, note, event_id),
    )
    conn.commit()
