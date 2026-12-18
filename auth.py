"""
auth.py
-------
Streamlit session-state helpers for the Population Demographics Analysis System.

This module owns ONLY session state management.
All database operations are delegated to database.py.

Session state keys
------------------
  auth_logged_in   bool   — True when a user is authenticated
  auth_user        dict   — {id, full_name, username, email, role, is_active}
  auth_page        str    — current auth page: 'login' | 'register'
"""

import streamlit as st

# ---------------------------------------------------------------------------
# Session-state key constants  (import these in other modules to avoid typos)
# ---------------------------------------------------------------------------

SESSION_LOGGED_IN = "auth_logged_in"
SESSION_USER      = "auth_user"        # full user dict from database.authenticate()
SESSION_PAGE      = "auth_page"        # 'login' | 'register'


# ---------------------------------------------------------------------------
# Initialisation  (call once at the very top of app.py)
# ---------------------------------------------------------------------------

def init_session() -> None:
    """Ensure all auth session-state keys exist with safe defaults."""
    defaults = {
        SESSION_LOGGED_IN: False,
        SESSION_USER:      {},
        SESSION_PAGE:      "login",
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


# ---------------------------------------------------------------------------
# Predicates
# ---------------------------------------------------------------------------

def is_logged_in() -> bool:
    return bool(st.session_state.get(SESSION_LOGGED_IN, False))


def is_admin() -> bool:
    user = st.session_state.get(SESSION_USER, {})
    return user.get("role") == "admin"


# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------

def get_user() -> dict:
    """Return the full user dict (empty dict if not logged in)."""
    return st.session_state.get(SESSION_USER, {})


def get_full_name() -> str:
    return get_user().get("full_name", "")


def get_username() -> str:
    return get_user().get("username", "")


def get_role() -> str:
    return get_user().get("role", "user")


def get_current_page() -> str:
    return st.session_state.get(SESSION_PAGE, "login")


# ---------------------------------------------------------------------------
# Mutators
# ---------------------------------------------------------------------------

def login_user(user_dict: dict) -> None:
    """Set session state after a successful authentication."""
    st.session_state[SESSION_LOGGED_IN] = True
    st.session_state[SESSION_USER]      = user_dict
    st.session_state[SESSION_PAGE]      = "login"


def logout_user() -> None:
    """Clear auth state and reset data-related session keys."""
    st.session_state[SESSION_LOGGED_IN] = False
    st.session_state[SESSION_USER]      = {}
    st.session_state[SESSION_PAGE]      = "login"
    # Clear any loaded dataset so the next user starts fresh
    for key in ("df_clean", "df_raw", "quality"):
        st.session_state[key] = None


def go_to_page(page: str) -> None:
    """Navigate between auth pages: 'login' | 'register'."""
    st.session_state[SESSION_PAGE] = page
