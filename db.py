"""SQLite database layer for users, patients, doctors, reports, chat, and audit logs."""

from datetime import datetime, timezone
from pathlib import Path
import os
import sqlite3

from werkzeug.security import generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"
DEFAULT_DB_PATH = INSTANCE_DIR / "app.db"


def utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_db_path(app=None):
    if app is not None and app.config.get("DB_PATH"):
        return Path(app.config["DB_PATH"])
    return DEFAULT_DB_PATH


def get_connection(db_path=None):
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path=None):
    """Create all required tables idempotently."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('patient', 'doctor', 'admin')),
                contact_details TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE,
                patient_id TEXT NOT NULL UNIQUE COLLATE NOCASE,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS doctors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE,
                qualification TEXT NOT NULL,
                registration_number TEXT NOT NULL UNIQUE COLLATE NOCASE,
                approval_status TEXT NOT NULL DEFAULT 'PENDING'
                    CHECK (approval_status IN ('PENDING', 'APPROVED', 'REJECTED')),
                reviewed_by INTEGER,
                reviewed_at TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (reviewed_by) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_code TEXT UNIQUE,
                patient_record_id INTEGER,
                uploaded_by_user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                image_format TEXT NOT NULL,
                original_size TEXT NOT NULL,
                model_name TEXT NOT NULL,
                predicted_class TEXT NOT NULL
                    CHECK (predicted_class IN ('COVID', 'NORMAL', 'PNEUMONIA')),
                covid_prob REAL NOT NULL,
                normal_prob REAL NOT NULL,
                pneumonia_prob REAL NOT NULL,
                top_confidence REAL NOT NULL,
                original_image_path TEXT,
                gradcam_image_path TEXT,
                explanation TEXT DEFAULT '',
                explanation_status TEXT DEFAULT 'UNAVAILABLE',
                explanation_provider TEXT DEFAULT '',
                explanation_model TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (patient_record_id) REFERENCES patients(id) ON DELETE CASCADE,
                FOREIGN KEY (uploaded_by_user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chat_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                patient_record_id INTEGER,
                report_id INTEGER,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (patient_record_id) REFERENCES patients(id) ON DELETE SET NULL,
                FOREIGN KEY (report_id) REFERENCES reports(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                sender_role TEXT NOT NULL CHECK (sender_role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_user_id INTEGER,
                action TEXT NOT NULL,
                target_type TEXT,
                target_id INTEGER,
                details TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (actor_user_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_patients_patient_id ON patients(patient_id);
            CREATE INDEX IF NOT EXISTS idx_doctors_status ON doctors(approval_status);
            CREATE INDEX IF NOT EXISTS idx_reports_patient ON reports(patient_record_id);
            CREATE INDEX IF NOT EXISTS idx_chat_sessions_user ON chat_sessions(user_id);
            CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id);
            """
        )
        # Idempotent migration for existing databases created before report fields were added
        existing_cols = {
            r[1] for r in conn.execute("PRAGMA table_info(reports)").fetchall()
        }
        for col_name, col_type in (
            ("report_code", "TEXT"),
            ("original_image_path", "TEXT"),
            ("gradcam_image_path", "TEXT"),
            ("explanation", "TEXT DEFAULT ''"),
            ("explanation_status", "TEXT DEFAULT 'UNAVAILABLE'"),
            ("explanation_provider", "TEXT DEFAULT ''"),
            ("explanation_model", "TEXT DEFAULT ''"),
        ):
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE reports ADD COLUMN {col_name} {col_type}")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_reports_code ON reports(report_code)"
        )
        cs_cols = {
            r[1] for r in conn.execute("PRAGMA table_info(chat_sessions)").fetchall()
        }
        if "report_id" not in cs_cols:
            conn.execute("ALTER TABLE chat_sessions ADD COLUMN report_id INTEGER")
        u_cols = {
            r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()
        }
        if "is_active" not in u_cols:
            conn.execute("ALTER TABLE users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1")
        for col_name, col_type in (
            ("phone_number", "TEXT"),
            ("email_verified", "INTEGER NOT NULL DEFAULT 0"),
            ("phone_verified", "INTEGER NOT NULL DEFAULT 0"),
            ("email_verified_at", "TEXT"),
            ("phone_verified_at", "TEXT"),
        ):
            if col_name not in u_cols:
                conn.execute(f"ALTER TABLE users ADD COLUMN {col_name} {col_type}")
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_phone_unique
            ON users(phone_number)
            WHERE phone_number IS NOT NULL AND phone_number != ''
            """
        )

        # OTP storage (hashed codes only) and persistent rate limiting
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS registration_otps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                reg_session_id TEXT NOT NULL,
                channel TEXT NOT NULL CHECK (channel IN ('email', 'phone')),
                target TEXT NOT NULL,
                otp_hash TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 5,
                is_used INTEGER NOT NULL DEFAULT 0,
                verified_at TEXT,
                verified_epoch INTEGER,
                consumed_at TEXT,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_reg_otps_lookup
            ON registration_otps(reg_session_id, channel, target, id);

            CREATE TABLE IF NOT EXISTS verification_rate_limits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bucket_key TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_rate_limits_bucket
            ON verification_rate_limits(bucket_key, created_at);

            CREATE TABLE IF NOT EXISTS support_queries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id TEXT NOT NULL UNIQUE,
                user_id INTEGER,
                patient_code TEXT,
                sender_type TEXT NOT NULL CHECK (sender_type IN ('public', 'patient')),
                sender_name TEXT NOT NULL,
                sender_email TEXT NOT NULL,
                subject TEXT NOT NULL,
                message TEXT NOT NULL,
                admin_reply TEXT DEFAULT '',
                replied_by INTEGER,
                status TEXT NOT NULL DEFAULT 'NEW' CHECK (status IN ('NEW', 'IN_PROGRESS', 'RESOLVED')),
                created_at TEXT NOT NULL,
                replied_at TEXT,
                email_notification_status TEXT NOT NULL DEFAULT 'PENDING',
                reply_email_status TEXT DEFAULT '',
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
                FOREIGN KEY (replied_by) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_support_queries_user ON support_queries(user_id);
            CREATE INDEX IF NOT EXISTS idx_support_queries_status ON support_queries(status);
            CREATE INDEX IF NOT EXISTS idx_support_queries_qid ON support_queries(query_id);
            """
        )
        conn.commit()
    finally:
        conn.close()


def log_audit(conn, actor_user_id, action, target_type=None, target_id=None, details=""):
    conn.execute(
        """
        INSERT INTO audit_logs (actor_user_id, action, target_type, target_id, details, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (actor_user_id, action, target_type, target_id, details, utc_now_iso()),
    )


def bootstrap_admin_from_env(db_path=None):
    """Create the initial admin account from environment variables only.

    Required environment variables:
      INITIAL_ADMIN_EMAIL
      INITIAL_ADMIN_PASSWORD
    Optional:
      INITIAL_ADMIN_NAME (default: 'System Admin')
      INITIAL_ADMIN_CONTACT (default: 'Not provided')

    Never hardcodes credentials. Safe to call repeatedly (idempotent).
    """
    email = (os.environ.get("INITIAL_ADMIN_EMAIL") or "").strip().lower()
    password = os.environ.get("INITIAL_ADMIN_PASSWORD") or ""
    full_name = (os.environ.get("INITIAL_ADMIN_NAME") or "System Admin").strip()
    contact = (os.environ.get("INITIAL_ADMIN_CONTACT") or "Not provided").strip()

    conn = get_connection(db_path)
    try:
        admin_count = conn.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'admin'"
        ).fetchone()[0]

        # Strictly create an initial admin ONLY if no admin account already exists.
        if admin_count > 0:
            return False

        if not email or not password:
            print(
                "INFO: No admin account exists yet. Set INITIAL_ADMIN_EMAIL and "
                "INITIAL_ADMIN_PASSWORD in .env and restart to bootstrap one."
            )
            return False

        if len(password) < 8:
            print("WARNING: INITIAL_ADMIN_PASSWORD must be at least 8 characters; admin not created.")
            return False

        existing = conn.execute(
            "SELECT id, role FROM users WHERE email = ?", (email,)
        ).fetchone()
        if existing:
            return False

        pw_hash = generate_password_hash(password)
        cur = conn.execute(
            """
            INSERT INTO users (full_name, email, password_hash, role, contact_details, created_at)
            VALUES (?, ?, ?, 'admin', ?, ?)
            """,
            (full_name, email, pw_hash, contact, utc_now_iso()),
        )
        log_audit(conn, cur.lastrowid, "ADMIN_BOOTSTRAPPED", "user", cur.lastrowid, f"email={email}")
        conn.commit()
        print(f"Bootstrapped initial admin account: {email}")
        return True
    finally:
        conn.close()
