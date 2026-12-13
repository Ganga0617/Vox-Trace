import sqlite3
from src.core.config import DATABASE_DIR

DB_PATH = DATABASE_DIR / "voxtrace.db"

def init_db():
    """Initialize database with history table."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY,
            filename TEXT,
            verdict TEXT,
            confidence REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def save_to_history(filename, verdict, confidence):
    """Save analysis result to database."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        "INSERT INTO history (filename, verdict, confidence) VALUES (?, ?, ?)",
        (filename, verdict, confidence)
    )
    conn.commit()
    conn.close()

# Initialize on import
init_db()