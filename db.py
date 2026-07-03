from pathlib import Path
import sqlite3
from typing import Optional

from werkzeug.security import generate_password_hash


BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "database" / "student_system.db"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            );
            """
        )
        _migrate_users_table(conn)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                roll_no INTEGER PRIMARY KEY,
                name TEXT,
                attendance REAL,
                assignments_score REAL,
                midterm_score REAL,
                internal_score REAL,
                study_hours REAL,
                performance TEXT,
                teacher_note TEXT
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no INTEGER,
                assignments_score REAL,
                midterm_score REAL,
                internal_score REAL,
                predicted_endterm REAL,
                total_score REAL,
                predicted_label TEXT,
                date_time TEXT,
                FOREIGN KEY (roll_no) REFERENCES students(roll_no)
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_reflections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no INTEGER,
                goal TEXT,
                feedback TEXT,
                status TEXT DEFAULT 'Pending',
                date_time TEXT,
                FOREIGN KEY (roll_no) REFERENCES students(roll_no)
            );
            """
        )
        _migrate_reflections_table(conn)
        _migrate_students_table(conn)
        _ensure_default_users(conn)
    conn.close()


def _ensure_default_users(conn: sqlite3.Connection) -> None:
    defaults = [
        ("admin", "admin123", "admin", None),
        ("teacher", "teacher123", "teacher", None),
        ("student101", "student123", "student", 101),
    ]
    for username, password, role, roll_no in defaults:
        exists = conn.execute(
            "SELECT 1 FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        if not exists:
            conn.execute(
                "INSERT INTO users (username, password_hash, role, roll_no) VALUES (?, ?, ?, ?)",
                (username, generate_password_hash(password), role, roll_no),
            )


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    columns = conn.execute(f"PRAGMA table_info({table});").fetchall()
    return any(col["name"] == column for col in columns)


def _migrate_users_table(conn: sqlite3.Connection) -> None:
    # Add role and roll_no columns if this is an older database
    if not _column_exists(conn, "users", "role"):
        conn.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'student';")
    if not _column_exists(conn, "users", "roll_no"):
        conn.execute("ALTER TABLE users ADD COLUMN roll_no INTEGER;")
    # Backfill role if needed
    conn.execute("UPDATE users SET role = 'student' WHERE role IS NULL OR role = '';")


def _migrate_reflections_table(conn: sqlite3.Connection) -> None:
    if not _column_exists(conn, "student_reflections", "status"):
        conn.execute("ALTER TABLE student_reflections ADD COLUMN status TEXT DEFAULT 'Pending';")


def _migrate_students_table(conn: sqlite3.Connection) -> None:
    if not _column_exists(conn, "students", "teacher_note"):
        conn.execute("ALTER TABLE students ADD COLUMN teacher_note TEXT;")


def create_user(username: str, password_hash: str, role: str = "student", roll_no: int | None = None) -> bool:
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, role, roll_no) VALUES (?, ?, ?, ?)",
                (username, password_hash, role, roll_no),
            )
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def get_user(username: str) -> Optional[sqlite3.Row]:
    conn = get_connection()
    user = conn.execute(
        "SELECT id, username, password_hash, role, roll_no FROM users WHERE username = ?",
        (username,),
    ).fetchone()
    conn.close()
    return user


def user_exists(username: str, conn: sqlite3.Connection | None = None) -> bool:
    should_close = False
    if conn is None:
        conn = get_connection()
        should_close = True
    row = conn.execute(
        "SELECT 1 FROM users WHERE username = ?",
        (username,),
    ).fetchone()
    if should_close:
        conn.close()
    return row is not None


def list_students(limit: int = 200) -> list[sqlite3.Row]:
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT roll_no, name, attendance, assignments_score, midterm_score,
               internal_score, study_hours, performance, teacher_note
        FROM students
        ORDER BY roll_no
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()
    return rows


def get_student(roll_no: int) -> Optional[sqlite3.Row]:
    conn = get_connection()
    row = conn.execute(
        """
        SELECT roll_no, name, attendance, assignments_score, midterm_score,
               internal_score, study_hours, performance, teacher_note
        FROM students
        WHERE roll_no = ?
        """,
        (roll_no,),
    ).fetchone()
    conn.close()
    return row


def get_student_base(roll_no: int) -> Optional[sqlite3.Row]:
    conn = get_connection()
    row = conn.execute(
        """
        SELECT roll_no, name, attendance, assignments_score, midterm_score,
               internal_score, study_hours, teacher_note
        FROM students
        WHERE roll_no = ?
        """,
        (roll_no,),
    ).fetchone()
    conn.close()
    return row


def upsert_student(record: dict) -> None:
    conn = get_connection()
    with conn:
        existing = conn.execute(
            "SELECT roll_no FROM students WHERE roll_no = ?",
            (record["roll_no"],),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE students
                SET name = ?, attendance = ?, assignments_score = ?, midterm_score = ?,
                    internal_score = ?, study_hours = ?, performance = ?, teacher_note = ?
                WHERE roll_no = ?
                """,
                (
                    record["name"],
                    record["attendance"],
                    record["assignments_score"],
                    record["midterm_score"],
                    record["internal_score"],
                    record["study_hours"],
                    record["performance"],
                    record.get("teacher_note", ""),
                    record["roll_no"],
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO students
                (roll_no, name, attendance, assignments_score, midterm_score,
                 internal_score, study_hours, performance, teacher_note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["roll_no"],
                    record["name"],
                    record["attendance"],
                    record["assignments_score"],
                    record["midterm_score"],
                    record["internal_score"],
                    record["study_hours"],
                    record["performance"],
                    record.get("teacher_note", ""),
                ),
            )
    conn.close()


def delete_student(roll_no: int) -> None:
    conn = get_connection()
    with conn:
        conn.execute("DELETE FROM students WHERE roll_no = ?", (roll_no,))
    conn.close()


def update_teacher_note(roll_no: int, note: str) -> None:
    conn = get_connection()
    with conn:
        conn.execute(
            "UPDATE students SET teacher_note = ? WHERE roll_no = ?",
            (note, roll_no),
        )
    conn.close()

def update_student_performance(roll_no: int, performance: str) -> None:
    conn = get_connection()
    with conn:
        conn.execute(
            "UPDATE students SET performance = ? WHERE roll_no = ?",
            (performance, roll_no),
        )
    conn.close()


def reset_all_performance() -> None:
    conn = get_connection()
    with conn:
        conn.execute("UPDATE students SET performance = ''")
    conn.close()


def add_reflection(roll_no: int, goal: str, feedback: str, date_time: str) -> None:
    conn = get_connection()
    with conn:
        conn.execute(
            """
            INSERT INTO student_reflections (roll_no, goal, feedback, status, date_time)
            VALUES (?, ?, ?, ?, ?)
            """,
            (roll_no, goal, feedback, "Pending", date_time),
        )
    conn.close()


def get_reflections(roll_no: int, limit: int = 10) -> list[sqlite3.Row]:
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT id, goal, feedback, status, date_time
        FROM student_reflections
        WHERE roll_no = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (roll_no, limit),
    ).fetchall()
    conn.close()
    return rows


def get_latest_reflections(limit: int = 20) -> list[sqlite3.Row]:
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT r.date_time, r.goal, r.feedback, r.status, s.roll_no, s.name
        FROM student_reflections r
        JOIN students s ON s.roll_no = r.roll_no
        ORDER BY r.id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()
    return rows


def update_reflection_status(reflection_id: int, roll_no: int, status: str) -> None:
    conn = get_connection()
    with conn:
        conn.execute(
            """
            UPDATE student_reflections
            SET status = ?
            WHERE id = ? AND roll_no = ?
            """,
            (status, reflection_id, roll_no),
        )
    conn.close()


def update_user_password(username: str, password_hash: str) -> bool:
    conn = get_connection()
    with conn:
        row = conn.execute(
            "SELECT 1 FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        if not row:
            conn.close()
            return False
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE username = ?",
            (password_hash, username),
        )
    conn.close()
    return True


def add_prediction_history(
    roll_no: int,
    assignments_score: float,
    unit_test_score: float,
    internal_score: float,
    predicted_endterm: float,
    total_score: float,
    predicted_label: str,
    date_time: str,
) -> None:
    conn = get_connection()
    with conn:
        conn.execute(
            """
            INSERT INTO prediction_history
            (roll_no, assignments_score, midterm_score, internal_score,
             predicted_endterm, total_score, predicted_label, date_time)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                roll_no,
                assignments_score,
                unit_test_score,
                internal_score,
                predicted_endterm,
                total_score,
                predicted_label,
                date_time,
            ),
        )
    conn.close()


def get_prediction_history(roll_no: int, limit: int = 10) -> list[sqlite3.Row]:
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT predicted_label, total_score, date_time
        FROM prediction_history
        WHERE roll_no = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (roll_no, limit),
    ).fetchall()
    conn.close()
    return rows


def upsert_students_from_csv(file_stream) -> tuple[int, int, list[dict]]:
    import csv
    import re

    reader = csv.DictReader((line.decode("utf-8") for line in file_stream))
    required = {
        "roll_no",
        "name",
        "attendance",
        "assignments_score",
        "unit_test_score",
        "internal_score",
        "study_hours",
    }

    if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
        raise ValueError(
            "CSV must include columns: roll_no,name,attendance,assignments_score,unit_test_score,"
            "internal_score,study_hours"
        )

    conn = get_connection()
    created = 0
    updated = 0
    created_accounts: list[dict] = []
    with conn:
        for row in reader:
            roll_no = int(row["roll_no"])
            existing = conn.execute(
                "SELECT roll_no FROM students WHERE roll_no = ?", (roll_no,)
            ).fetchone()

            if existing:
                conn.execute(
                    """
                    UPDATE students
                    SET name = ?, attendance = ?, assignments_score = ?, midterm_score = ?,
                        internal_score = ?, study_hours = ?
                    WHERE roll_no = ?
                    """,
                    (
                        row["name"],
                        float(row["attendance"]),
                        float(row["assignments_score"]),
                        float(row["unit_test_score"]),
                        float(row["internal_score"]),
                        float(row["study_hours"]),
                        roll_no,
                    ),
                )
                updated += 1
            else:
                conn.execute(
                    """
                    INSERT INTO students
                    (roll_no, name, attendance, assignments_score, midterm_score,
                     internal_score, study_hours, performance)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        roll_no,
                        row["name"],
                        float(row["attendance"]),
                        float(row["assignments_score"]),
                        float(row["unit_test_score"]),
                        float(row["internal_score"]),
                        float(row["study_hours"]),
                        "",
                    ),
                )
                created += 1

            # Auto-create student login accounts if missing
            name = str(row["name"]).strip().lower()
            base = re.sub(r"[^a-z0-9]+", "", name) or "student"
            username = base
            if user_exists(username, conn):
                username = f"{base}{roll_no}"
            if not user_exists(username, conn):
                password = f"{base}{roll_no}"
                conn.execute(
                    "INSERT INTO users (username, password_hash, role, roll_no) VALUES (?, ?, ?, ?)",
                    (username, generate_password_hash(password), "student", roll_no),
                )
                created_accounts.append(
                    {"username": username, "password": password, "roll_no": roll_no}
                )

    conn.close()
    return created, updated, created_accounts
