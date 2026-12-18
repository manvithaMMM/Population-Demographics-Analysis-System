"""
login_page.py
-------------
Renders the professional login page for the Population Demographics Analysis System.

Exports
-------
render_login_page()   — called by app.py when no user is authenticated
"""

import streamlit as st
from database import authenticate
from auth import login_user, go_to_page

# ---------------------------------------------------------------------------
# Shared page CSS  (injected once; also used by register_page.py)
# ---------------------------------------------------------------------------

AUTH_PAGE_CSS = """
<style>
/* ---- Hide Streamlit chrome on auth pages ---- */
[data-testid="stSidebar"]        { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }
header[data-testid="stHeader"]   { background: transparent !important; }
#MainMenu                        { visibility: hidden !important; }
footer                           { visibility: hidden !important; }

/* ---- Full-page gradient ---- */
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #1e40af 100%) !important;
    min-height: 100vh;
}

/* ---- Auth card ---- */
.auth-card {
    background: #ffffff;
    border-radius: 18px;
    padding: 44px 42px 36px 42px;
    box-shadow: 0 24px 64px rgba(0,0,0,0.38);
    max-width: 480px;
    margin: 0 auto;
}

/* ---- Logo & headings ---- */
.auth-logo   { font-size: 54px; text-align: center; line-height: 1; margin-bottom: 6px; }
.auth-title  { font-size: 21px; font-weight: 700; color: #1f2328; text-align: center;
               letter-spacing: -0.3px; margin-bottom: 3px; }
.auth-sub    { font-size: 13px; color: #57606a; text-align: center;
               margin-bottom: 22px; line-height: 1.5; }

/* ---- Illustration strip ---- */
.demo-strip  { display:flex; justify-content:center; gap:10px;
               margin-bottom:20px; flex-wrap:wrap; }
.demo-pill   { background:linear-gradient(135deg,#eff6ff,#dbeafe);
               border:1px solid #bfdbfe; border-radius:20px;
               padding:4px 12px; font-size:11.5px; color:#1e40af;
               font-weight:500; white-space:nowrap; }

/* ---- Divider ---- */
.auth-divider { border:none; border-top:1px solid #e5e7eb; margin:0 0 22px 0; }

/* ---- Info / hint box ---- */
.auth-info {
    background:#eff6ff; border:1px solid #bfdbfe; border-radius:8px;
    padding:10px 13px; margin-bottom:18px; font-size:12px; color:#1e40af;
    line-height:1.6;
}

/* ---- Error box ---- */
.auth-error {
    background:#fef2f2; border:1px solid #fca5a5; border-radius:8px;
    padding:11px 13px; margin:10px 0 4px 0; font-size:13px; color:#991b1b;
}

/* ---- Success box ---- */
.auth-success {
    background:#f0fdf4; border:1px solid #bbf7d0; border-radius:8px;
    padding:11px 13px; margin:10px 0 4px 0; font-size:13px; color:#166534;
}

/* ---- Primary button (Sign In / Register) ---- */
div[data-testid="stForm"] .stButton > button,
.auth-primary-btn .stButton > button {
    background: linear-gradient(90deg,#1d4ed8,#3b82f6) !important;
    color:#fff !important; font-size:14.5px !important; font-weight:600 !important;
    border:none !important; border-radius:8px !important;
    padding:11px 0 !important; width:100% !important;
    cursor:pointer !important; letter-spacing:0.3px !important;
    transition:opacity 0.18s !important;
}
div[data-testid="stForm"] .stButton > button:hover { opacity:0.91 !important; }

/* ---- Secondary / link buttons ---- */
.auth-secondary .stButton > button {
    background: transparent !important;
    color: #3b82f6 !important;
    border: 1.5px solid #bfdbfe !important;
    border-radius: 8px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    padding: 9px 0 !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: background 0.15s !important;
}
.auth-secondary .stButton > button:hover {
    background: #eff6ff !important;
}

/* ---- Forgot password link ---- */
.forgot-link {
    text-align: right; font-size: 12px; color: #3b82f6;
    margin-top: -4px; margin-bottom: 10px; cursor: pointer;
}

/* ---- Page footer ---- */
.auth-footer {
    text-align:center; font-size:11px; color:#9ca3af;
    margin-top:20px; padding-top:14px; border-top:1px solid #f3f4f6;
}

/* ---- Streamlit form spacing ---- */
div[data-testid="stForm"] { border: none !important; padding: 0 !important; }
</style>
"""

# ---------------------------------------------------------------------------
# SVG illustration
# ---------------------------------------------------------------------------

_SVG = """
<svg viewBox="0 0 420 90" xmlns="http://www.w3.org/2000/svg"
     style="width:100%;max-width:400px;display:block;margin:0 auto 16px auto;">
  <rect width="420" height="90" rx="10" fill="#eff6ff"/>
  <rect x="18"  y="38" width="24" height="42" rx="3" fill="#93c5fd"/>
  <rect x="50"  y="22" width="24" height="58" rx="3" fill="#3b82f6"/>
  <rect x="82"  y="30" width="24" height="50" rx="3" fill="#60a5fa"/>
  <rect x="114" y="14" width="24" height="66" rx="3" fill="#2563eb"/>
  <rect x="146" y="26" width="24" height="54" rx="3" fill="#3b82f6"/>
  <rect x="178" y="42" width="24" height="38" rx="3" fill="#93c5fd"/>
  <rect x="210" y="34" width="24" height="46" rx="3" fill="#60a5fa"/>
  <polyline points="270,70 295,48 320,56 345,30 370,40 400,22"
            fill="none" stroke="#f59e0b" stroke-width="2.5"
            stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="270" cy="70" r="3.5" fill="#f59e0b"/>
  <circle cx="295" cy="48" r="3.5" fill="#f59e0b"/>
  <circle cx="320" cy="56" r="3.5" fill="#f59e0b"/>
  <circle cx="345" cy="30" r="3.5" fill="#f59e0b"/>
  <circle cx="370" cy="40" r="3.5" fill="#f59e0b"/>
  <circle cx="400" cy="22" r="3.5" fill="#f59e0b"/>
  <text x="210" y="9" text-anchor="middle" font-size="8.5" fill="#6b7280"
        font-family="sans-serif">Population Demographics Analysis System</text>
</svg>
"""


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render_login_page() -> None:
    """Render the login page. On success: sets session state and reruns."""

    st.markdown(AUTH_PAGE_CSS, unsafe_allow_html=True)

    _, center, _ = st.columns([1, 2.4, 1])
    with center:
        st.markdown('<div class="auth-logo">📊</div>', unsafe_allow_html=True)
        st.markdown('<div class="auth-title">Population Demographics Analysis</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="auth-sub">Government Demographic Data Analytics Platform<br>'
            'Sign in to access your dashboard</div>',
            unsafe_allow_html=True,
        )

        st.markdown(_SVG, unsafe_allow_html=True)

        st.markdown(
            '<div class="demo-strip">'
            '<span class="demo-pill">📈 Population Trends</span>'
            '<span class="demo-pill">⚧ Gender Analysis</span>'
            '<span class="demo-pill">💰 Income Stats</span>'
            '<span class="demo-pill">🗺️ Regional Data</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<hr class="auth-divider"/>', unsafe_allow_html=True)

        st.markdown(
            '<div class="auth-info">'
            '🔐 <strong>Default admin:</strong> username <strong>admin</strong> '
            '&nbsp;·&nbsp; password <strong>Admin@1234</strong><br>'
            'New users can register a free account below.'
            '</div>',
            unsafe_allow_html=True,
        )

        # ---- Login form ----
        with st.form(key="login_form", clear_on_submit=False):
            identifier = st.text_input(
                "Username or Email",
                placeholder="Enter your username or email",
            )
            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password",
            )
            show_hint = st.checkbox("Show password hint")
            st.markdown("<div style='height:2px'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("🔐  Sign In", use_container_width=True)

        # Password hint (outside form to avoid rerun loop)
        if show_hint and password:
            if len(password) > 2:
                masked = password[0] + ("•" * (len(password) - 2)) + password[-1]
            else:
                masked = "•" * len(password)
            st.caption(f"Password hint: `{masked}`")

        # Process submission
        if submitted:
            if not identifier.strip() or not password:
                st.markdown(
                    '<div class="auth-error">⚠️ Please enter your username/email and password.</div>',
                    unsafe_allow_html=True,
                )
            else:
                with st.spinner("Signing in…"):
                    ok, result = authenticate(identifier.strip(), password)
                if ok:
                    login_user(result)   # result = user dict
                    st.rerun()
                else:
                    st.markdown(
                        f'<div class="auth-error">🚫 {result}</div>',
                        unsafe_allow_html=True,
                    )

        # ---- Forgot password notice ----
        st.markdown(
            '<div class="forgot-link">🔑 Forgot your password? Contact the administrator.</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

        # ---- Create account button ----
        st.markdown("**Don't have an account?**")
        with st.container():
            st.markdown('<div class="auth-secondary">', unsafe_allow_html=True)
            if st.button("✏️  Create New Account", use_container_width=True, key="login_goto_register"):
                go_to_page("register")
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="auth-footer">'
            'Population Demographics Analysis System &nbsp;·&nbsp; Secure Login<br>'
            'All data is processed locally on this server.'
            '</div>',
            unsafe_allow_html=True,
        )
