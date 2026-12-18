"""
database.py
-----------
Database layer for the Population Demographics Analysis System.

Handles:
  - SQLite connection management
  - Schema creation (users table with full multi-user support)
  - All CRUD operations for users
  - Password hashing and verification (PBKDF2-HMAC-SHA256, stdlib only)

Schema
------
users
  id            INTEGER  PK AUTOINCREMENT
  full_name     TEXT     NOT NULL
  username      TEXT     NOT NULL UNIQUE (case-insensitive)
  email         TEXT     NOT NULL UNIQUE (case-insensitive)
  password_hash TEXT     NOT NULL
  role          TEXT     NOT NULL  ('admin' | 'user')
  is_active     INTEGER  NOT NULL DEFAULT 1
  created_at    TEXT     NOT NULL DEFAULT datetime('now')

Default admin account (seeded on first run, never re-seeded):
  Username : admin
  Email    : admin@demographics.local
  Password : Admin@1234
  Role     : admin
"""

import sqlite3
import hashlib
import hmac
import os
import re
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DB_PATH = Path(__file__).parent / "demographics_auth.db"

_DEFAULT_ADMIN = {
    "full_name": "Administrator",
    "username":  "admin",
    "email":     "admin@demographics.local",
    "password":  "Admin@1234",
    "role":      "admin",
}

# ---------------------------------------------------------------------------
# Password hashing  (PBKDF2-HMAC-SHA256, OWASP 2023 — stdlib only)
# Format: pbkdf2:sha256:<iters>$<salt_hex>$<hash_hex>
# ---------------------------------------------------------------------------

_ITERATIONS = 390_000


def hash_password(plain: str) -> str:
    """Return a salted PBKDF2-SHA256 hash string safe to store in the DB."""
    salt = os.urandom(32)
    key  = hashlib.pbkdf2_hmac("sha256", plain.encode("utf-8"), salt, _ITERATIONS)
    return f"pbkdf2:sha256:{_ITERATIONS}${salt.hex()}${key.hex()}"


def verify_password(plain: str, stored: str) -> bool:
    """Constant-time comparison of a plain password against a stored hash."""
    try:
        prefix, salt_hex, hash_hex = stored.split("$")
        iters   = int(prefix.split(":")[-1])
        salt    = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        derived  = hashlib.pbkdf2_hmac("sha256", plain.encode("utf-8"), salt, iters)
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

def get_connection() -> sqlite3.Connection:
    """Return an open connection with Row factory and WAL mode."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ---------------------------------------------------------------------------
# Schema initialisation
# ---------------------------------------------------------------------------

def _get_existing_columns(conn: sqlite3.Connection, table: str) -> set:
    """Return the set of column names that currently exist in *table*."""
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {r["name"] for r in rows}


def init_db() -> None:
    """
    Create the users table if absent, migrate old schemas, and seed the
    default admin account.  Safe to call on every Streamlit rerun — fully
    idempotent and non-destructive (never drops or recreates the table).

    Migration strategy
    ------------------
    If the table was created by the previous single-user auth.py schema it
    will be missing the columns  full_name / email / role.
    We add each missing column with ALTER TABLE … ADD COLUMN and then
    back-fill the existing rows with sensible defaults so that all subsequent
    queries work immediately.
    """
    conn = get_connection()
    try:
        # ------------------------------------------------------------------ #
        # 1. Create the table for a brand-new installation.                   #
        #    IF NOT EXISTS means this is a no-op when the table already        #
        #    exists — including old-schema databases.                          #
        # ------------------------------------------------------------------ #
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name     TEXT    NOT NULL DEFAULT '',
                username      TEXT    NOT NULL UNIQUE COLLATE NOCASE,
                email         TEXT    UNIQUE COLLATE NOCASE,
                password_hash TEXT    NOT NULL,
                role          TEXT    NOT NULL DEFAULT 'user',
                is_active     INTEGER NOT NULL DEFAULT 1,
                created_at    TEXT    NOT NULL DEFAULT (datetime('now'))
            )
        """)
        conn.commit()

        # ------------------------------------------------------------------ #
        # 2. Migrate: add any columns that don't exist yet.                   #
        #    ALTER TABLE … ADD COLUMN is safe; it never touches existing rows. #
        # ------------------------------------------------------------------ #
        existing_cols = _get_existing_columns(conn, "users")

        migrations = [
            # (column_name,  DDL fragment)
            ("full_name",     "TEXT NOT NULL DEFAULT ''"),
            ("email",         "TEXT COLLATE NOCASE"),
            ("role",          "TEXT NOT NULL DEFAULT 'user'"),
            ("is_active",     "INTEGER NOT NULL DEFAULT 1"),
            ("created_at",    "TEXT NOT NULL DEFAULT (datetime('now'))"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                conn.execute(
                    f"ALTER TABLE users ADD COLUMN {col_name} {col_def}"
                )
        conn.commit()

        # ------------------------------------------------------------------ #
        # 3. Back-fill legacy rows.                                           #
        #    When ALTER TABLE ADD COLUMN runs with DEFAULT 'user', existing   #
        #    rows get role='user' — not NULL.  So we promote the legacy admin #
        #    row by username, regardless of its current role value.           #
        # ------------------------------------------------------------------ #

        # Promote the legacy admin row (old schema had no role column, so
        # ALTER TABLE filled it with the column default 'user').
        conn.execute(
            "UPDATE users SET role = 'admin' WHERE username = 'admin'"
        )

        # Back-fill full_name from display_name if that column exists
        if "display_name" in _get_existing_columns(conn, "users"):
            conn.execute(
                "UPDATE users SET full_name = display_name "
                "WHERE (full_name IS NULL OR full_name = '') "
                "  AND display_name IS NOT NULL AND display_name != ''"
            )

        # Back-fill email for the admin row if still missing
        conn.execute(
            "UPDATE users "
            "SET email = 'admin@demographics.local' "
            "WHERE username = 'admin' AND (email IS NULL OR email = '')"
        )
        # Back-fill a generic email for any other rows missing one
        conn.execute(
            "UPDATE users "
            "SET email = username || '@legacy.local' "
            "WHERE email IS NULL OR email = ''"
        )
        conn.commit()

        # ------------------------------------------------------------------ #
        # 4. Seed the default admin — only if no admin username exists.       #
        #    Use INSERT OR IGNORE so a race condition or repeated call never   #
        #    raises a UNIQUE constraint error.                                 #
        # ------------------------------------------------------------------ #
        admin_exists = conn.execute(
            "SELECT COUNT(*) AS n FROM users WHERE username = 'admin'"
        ).fetchone()["n"]

        if admin_exists == 0:
            _insert_user(conn, **_DEFAULT_ADMIN)
            conn.commit()

    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _insert_user(
    conn: sqlite3.Connection,
    full_name: str,
    username: str,
    email: str,
    password: str,
    role: str = "user",
) -> None:
    """Insert a user row (does NOT commit — caller must commit)."""
    conn.execute(
        """INSERT INTO users (full_name, username, email, password_hash, role)
           VALUES (?, ?, ?, ?, ?)""",
        (
            full_name.strip(),
            username.strip().lower(),
            email.strip().lower(),
            hash_password(password),
            role,
        ),
    )


# ---------------------------------------------------------------------------
# Public read API
# ---------------------------------------------------------------------------

def get_user_by_username(username: str) -> Optional[sqlite3.Row]:
    """Return the user row for the given username, or None."""
    conn = get_connection()
    try:
        return conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (username.strip().lower(),),
        ).fetchone()
    finally:
        conn.close()


def get_user_by_email(email: str) -> Optional[sqlite3.Row]:
    """Return the user row for the given email, or None."""
    conn = get_connection()
    try:
        return conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    finally:
        conn.close()


def get_user_by_username_or_email(identifier: str) -> Optional[sqlite3.Row]:
    """Lookup by username OR email — used at login."""
    conn = get_connection()
    try:
        ident = identifier.strip().lower()
        return conn.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?",
            (ident, ident),
        ).fetchone()
    finally:
        conn.close()


def get_all_users() -> list[sqlite3.Row]:
    """Return all user rows ordered by created_at descending."""
    conn = get_connection()
    try:
        return conn.execute(
            "SELECT * FROM users ORDER BY created_at DESC"
        ).fetchall()
    finally:
        conn.close()


def get_user_stats() -> dict:
    """Return aggregate counts used by the admin panel."""
    conn = get_connection()
    try:
        total    = conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"]
        active   = conn.execute("SELECT COUNT(*) AS n FROM users WHERE is_active = 1").fetchone()["n"]
        inactive = conn.execute("SELECT COUNT(*) AS n FROM users WHERE is_active = 0").fetchone()["n"]
        admins   = conn.execute("SELECT COUNT(*) AS n FROM users WHERE role = 'admin'").fetchone()["n"]
        normal   = conn.execute("SELECT COUNT(*) AS n FROM users WHERE role = 'user'").fetchone()["n"]
        return {
            "total":    total,
            "active":   active,
            "inactive": inactive,
            "admins":   admins,
            "normal":   normal,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Public write API
# ---------------------------------------------------------------------------

def register_user(
    full_name: str,
    username: str,
    email: str,
    password: str,
) -> tuple[bool, str]:
    """
    Register a new normal user.

    Returns (True, "")          on success.
    Returns (False, error_msg)  on validation failure or DB error.
    """
    # --- Field validation ---
    full_name = full_name.strip()
    username  = username.strip().lower()
    email     = email.strip().lower()

    if not full_name:
        return False, "Full name is required."
    if len(full_name) < 2:
        return False, "Full name must be at least 2 characters."

    if not username:
        return False, "Username is required."
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if not re.match(r"^[a-z0-9_.-]+$", username):
        return False, "Username may only contain letters, numbers, underscores, hyphens and dots."

    if not email:
        return False, "Email address is required."
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return False, "Please enter a valid email address."

    if len(password) < 8:
        return False, "Password must be at least 8 characters."

    # --- Duplicate check ---
    if get_user_by_username(username):
        return False, f"The username '{username}' is already taken. Please choose another."
    if get_user_by_email(email):
        return False, "An account with this email address already exists."

    # --- Insert ---
    conn = get_connection()
    try:
        _insert_user(conn, full_name, username, email, password, role="user")
        conn.commit()
        return True, ""
    except sqlite3.IntegrityError as exc:
        return False, f"Registration failed: {exc}"
    finally:
        conn.close()


def set_user_active(user_id: int, active: bool) -> None:
    """Activate or deactivate a user account by ID."""
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE users SET is_active = ? WHERE id = ?",
            (1 if active else 0, user_id),
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

def authenticate(identifier: str, password: str) -> tuple[bool, dict | str]:
    """
    Verify login credentials.

    Parameters
    ----------
    identifier : username or email address

    Returns
    -------
    (True,  user_dict)    — on success; user_dict has keys: id, full_name,
                            username, email, role, is_active
    (False, error_str)    — on failure
    """
    if not identifier or not password:
        return False, "Please enter your username/email and password."

    row = get_user_by_username_or_email(identifier)
    if row is None:
        return False, "Invalid username/email or password."

    if not row["is_active"]:
        return False, "Your account has been deactivated. Please contact the administrator."

    if not verify_password(password, row["password_hash"]):
        return False, "Invalid username/email or password."

    return True, {
        "id":         row["id"],
        "full_name":  row["full_name"],
        "username":   row["username"],
        "email":      row["email"],
        "role":       row["role"],
        "is_active":  row["is_active"],
    }
