import sqlite3
import json
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

class SQLiteTaskQueue:
    """
    A lightweight, robust local Task Queue using SQLite.
    Brings Celery-like retry logic and durability to a Windows environment
    without requiring Redis or RabbitMQ.
    """
    def __init__(self, db_path: str = "generated/tasks.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            # Bug #12 fix: WAL mode allows concurrent reads alongside writes.
            # busy_timeout prevents immediate 'database is locked' errors —
            # SQLite will wait up to 5s before raising OperationalError.
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_name TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    status TEXT DEFAULT 'pending',
                    retries INTEGER DEFAULT 0,
                    max_retries INTEGER DEFAULT 3,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    error_msg TEXT
                )
            ''')
            conn.commit()

    def enqueue(self, task_name: str, payload: dict, max_retries: int = 3):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA busy_timeout=5000")
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO queue (task_name, payload, max_retries) VALUES (?, ?, ?)",
                (task_name, json.dumps(payload), max_retries)
            )
            job_id = cursor.lastrowid
            conn.commit()
            return job_id

    def fetch_next_task(self) -> Optional[Dict[str, Any]]:
        # Bug #12: WAL mode + exclusive lock prevents TOCTOU race between
        # concurrent callers (worker loop + any future parallel consumers).
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA busy_timeout=5000")
        conn.isolation_level = None  # autocommit mode — manage transaction manually
        cursor = conn.cursor()
        try:
            cursor.execute("BEGIN EXCLUSIVE")
            cursor.execute('''
                SELECT id, task_name, payload, retries, max_retries
                FROM queue
                WHERE status = 'pending'
                ORDER BY created_at ASC
                LIMIT 1
            ''')
            row = cursor.fetchone()

            if row:
                task_id, name, payload_str, retries, max_retries = row
                cursor.execute(
                    "UPDATE queue SET status = 'processing', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (task_id,)
                )
                cursor.execute("COMMIT")
                conn.close()
                return {
                    "task_id": task_id,
                    "task_name": name,
                    "payload": json.loads(payload_str),
                    "retries": retries,
                    "max_retries": max_retries,
                }
            cursor.execute("COMMIT")
            conn.close()
            return None
        except Exception:
            try:
                cursor.execute("ROLLBACK")
            except Exception:
                pass
            conn.close()
            raise

    def mark_success(self, task_id: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA busy_timeout=5000")
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE queue SET status = 'completed', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (task_id,)
            )
            conn.commit()

    def mark_failed(self, task_id: int, retries: int, max_retries: int, error_msg: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA busy_timeout=5000")
            cursor = conn.cursor()
            new_status = 'pending' if retries < max_retries else 'failed'
            cursor.execute(
                "UPDATE queue SET status = ?, retries = ?, error_msg = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (new_status, retries + 1, error_msg, task_id)
            )
            conn.commit()
            if new_status == 'failed':
                logger.error("Task %d completely failed after %d retries: %s", task_id, max_retries, error_msg)
