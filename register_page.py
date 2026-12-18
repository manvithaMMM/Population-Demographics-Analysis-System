"""
register_page.py
----------------
Renders the user registration page for the Population Demographics Analysis System.

Exports
-------
render_register_page()   — called by app.py when session page == 'register'
"""

import streamlit as st
from database import register_user
from auth import go_to_page
from login_page import AUTH_PAGE_CSS


def render_register_page() -> None:
    """Render the registration form. On success: redirect to login page."""

    st.markdown(AUTH_PAGE_CSS, unsafe_allow_html=True)

    _, center, _ = st.columns([1, 2.4, 1])
    with center:
        # ---- Header ----
        st.markdown('<div class="auth-logo">📝</div>', unsafe_allow_html=True)
        st.markdown('<div class="auth-title">Create Your Account</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="auth-sub">Population Demographics Analysis System<br>'
            'Register to access the analytics dashboard</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<hr class="auth-divider"/>', unsafe_allow_html=True)

        st.markdown(
            '<div class="auth-info">'
            'ℹ️ All new accounts are created as <strong>Normal User</strong> by default.<br>'
            'Admin access is managed exclusively by the system administrator.'
            '</div>',
            unsafe_allow_html=True,
        )

        # ---- Registration form ----
        with st.form(key="register_form", clear_on_submit=False):
            full_name = st.text_input(
                "Full Name *",
                placeholder="e.g. Jane Smith",
            )

            col1, col2 = st.columns(2)
            with col1:
                username = st.text_input(
                    "Username *",
                    placeholder="e.g. janesmith",
                    help="3–30 characters. Letters, numbers, underscores, hyphens, dots.",
                )
            with col2:
                email = st.text_input(
                    "Email Address *",
                    placeholder="e.g. jane@example.com",
                )

            password = st.text_input(
                "Password *",
                type="password",
                placeholder="Minimum 8 characters",
            )
            confirm_password = st.text_input(
                "Confirm Password *",
                type="password",
                placeholder="Re-enter your password",
            )

            show_hint = st.checkbox("Show password hint")

            st.markdown(
                '<div style="font-size:11.5px;color:#6b7280;margin:6px 0 10px 0;">'
                '* Required fields &nbsp;·&nbsp; Password must be at least 8 characters'
                '</div>',
                unsafe_allow_html=True,
            )

            submitted = st.form_submit_button("✅  Create Account", use_container_width=True)

        # Password hint outside form
        if show_hint and password:
            if len(password) > 2:
                masked = password[0] + ("•" * (len(password) - 2)) + password[-1]
            else:
                masked = "•" * len(password)
            st.caption(f"Password hint: `{masked}`")

        # ---- Process registration ----
        if submitted:
            # Client-side confirmation check first (fastest feedback)
            if password and confirm_password and password != confirm_password:
                st.markdown(
                    '<div class="auth-error">🚫 Passwords do not match. Please re-enter.</div>',
                    unsafe_allow_html=True,
                )
            else:
                with st.spinner("Creating your account…"):
                    ok, error_msg = register_user(
                        full_name=full_name,
                        username=username,
                        email=email,
                        password=password,
                    )

                if ok:
                    st.markdown(
                        '<div class="auth-success">'
                        '🎉 <strong>Account created successfully!</strong><br>'
                        'You can now sign in with your new credentials.'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    st.balloons()
                    # Give the user a moment to read the success message, then go to login
                    import time
                    time.sleep(1.8)
                    go_to_page("login")
                    st.rerun()
                else:
                    st.markdown(
                        f'<div class="auth-error">⚠️ {error_msg}</div>',
                        unsafe_allow_html=True,
                    )

        # ---- Back to login ----
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown("**Already have an account?**")
        with st.container():
            st.markdown('<div class="auth-secondary">', unsafe_allow_html=True)
            if st.button("← Back to Login", use_container_width=True, key="register_back_to_login"):
                go_to_page("login")
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="auth-footer">'
            'Population Demographics Analysis System &nbsp;·&nbsp; Secure Registration<br>'
            'Your password is hashed and never stored in plain text.'
            '</div>',
            unsafe_allow_html=True,
        )
