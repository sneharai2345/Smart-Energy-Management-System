
import sqlite3
import hashlib
import secrets
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "users.db"


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        310000
    ).hex()


def create_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                recovery_salt TEXT,
                recovery_hash TEXT
            )
        """)

        # Add recovery columns to existing databases
        columns = [
            row[1] for row in
            conn.execute("PRAGMA table_info(users)").fetchall()
        ]

        if "recovery_salt" not in columns:
            conn.execute(
                "ALTER TABLE users ADD COLUMN recovery_salt TEXT"
            )

        if "recovery_hash" not in columns:
            conn.execute(
                "ALTER TABLE users ADD COLUMN recovery_hash TEXT"
            )


def register_user(username, password):
    username = username.strip()

    if len(username) < 3:
        return False, "Username must have at least 3 characters.", None

    if len(password) < 8:
        return False, "Password must have at least 8 characters.", None

    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    # Generate a unique recovery code
    recovery_code = secrets.token_hex(8)
    recovery_salt = secrets.token_hex(16)
    recovery_hash = hash_password(recovery_code, recovery_salt)

    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""
                INSERT INTO users
                (username, salt, password_hash,
                 recovery_salt, recovery_hash)
                VALUES (?, ?, ?, ?, ?)
            """, (
                username,
                salt,
                password_hash,
                recovery_salt,
                recovery_hash
            ))

        return True, "Registration successful!", recovery_code

    except sqlite3.IntegrityError:
        return False, "Username already exists. Please choose another.", None


def login_user(username, password):
    username = username.strip()

    with sqlite3.connect(DB_PATH) as conn:
        user = conn.execute("""
            SELECT salt, password_hash
            FROM users
            WHERE username = ?
        """, (username,)).fetchone()

    if user is None:
        return False

    salt, stored_hash = user
    entered_hash = hash_password(password, salt)

    return secrets.compare_digest(entered_hash, stored_hash)


def reset_password(username, recovery_code, new_password):
    username = username.strip()
    recovery_code = recovery_code.strip()

    if len(new_password) < 8:
        return False, "New password must have at least 8 characters."

    with sqlite3.connect(DB_PATH) as conn:
        user = conn.execute("""
            SELECT recovery_salt, recovery_hash
            FROM users
            WHERE username = ?
        """, (username,)).fetchone()

        if user is None:
            return False, "Invalid username or recovery code."

        recovery_salt, stored_hash = user

        if not recovery_salt or not stored_hash:
            return False, "No recovery code is set for this account."

        entered_hash = hash_password(recovery_code, recovery_salt)

        if not secrets.compare_digest(entered_hash, stored_hash):
            return False, "Invalid username or recovery code."

        new_salt = secrets.token_hex(16)
        new_hash = hash_password(new_password, new_salt)

        conn.execute("""
            UPDATE users
            SET salt = ?, password_hash = ?
            WHERE username = ?
        """, (new_salt, new_hash, username))

    return True, "Password reset successful! You can now log in."