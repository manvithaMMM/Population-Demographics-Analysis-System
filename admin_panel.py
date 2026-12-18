"""
admin_panel.py
--------------
Admin Panel for the Population Demographics Analysis System.

Renders a full user-management interface accessible ONLY to users with role='admin'.
Called from app.py after login when the user clicks "Admin Panel" in the sidebar.

Exports
-------
render_admin_panel()   — renders the complete admin panel UI
"""

import streamlit as st
import pandas as pd
from database import get_all_users, get_user_stats, set_user_active
from auth import get_full_name, get_username


# ---------------------------------------------------------------------------
# Admin panel CSS
# ---------------------------------------------------------------------------

_ADMIN_CSS = """
<style>
/* ---- Admin stat cards ---- */
.admin-stat-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 20px 18px 16px 18px;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.admin-stat-label {
    font-size: 11px;
    color: #57606a;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 5px;
}
.admin-stat-value {
    font-size: 30px;
    font-weight: 700;
    color: #1f2328;
    line-height: 1.1;
}
.admin-stat-sub {
    font-size: 11.5px;
    color: #57606a;
    margin-top: 3px;
}

/* ---- Section header ---- */
.admin-section {
    font-size: 17px;
    font-weight: 600;
    color: #1f2328;
    border-left: 4px solid #7c5cd8;
    padding-left: 10px;
    margin: 24px 0 14px 0;
}

/* ---- Role badge ---- */
.badge-admin {
    background: #fef3c7; color: #92400e;
    padding: 2px 10px; border-radius: 20px;
    font-size: 11.5px; font-weight: 600;
}
.badge-user {
    background: #dbeafe; color: #1e40af;
    padding: 2px 10px; border-radius: 20px;
    font-size: 11.5px; font-weight: 600;
}
.badge-active {
    background: #dcfce7; color: #166534;
    padding: 2px 9px; border-radius: 20px;
    font-size: 11.5px; font-weight: 600;
}
.badge-inactive {
    background: #fee2e2; color: #991b1b;
    padding: 2px 9px; border-radius: 20px;
    font-size: 11.5px; font-weight: 600;
}

/* ---- Admin panel header ---- */
.admin-header {
    background: linear-gradient(90deg, #1e3a5f 0%, #3b82f6 100%);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 24px;
    color: #ffffff;
}
.admin-header-title {
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 2px;
}
.admin-header-sub {
    font-size: 13px;
    opacity: 0.80;
}
</style>
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stat_card(label: str, value: int, sub: str = "") -> str:
    sub_html = f'<div class="admin-stat-sub">{sub}</div>' if sub else ""
    return f"""
    <div class="admin-stat-card">
        <div class="admin-stat-label">{label}</div>
        <div class="admin-stat-value">{value:,}</div>
        {sub_html}
    </div>"""


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render_admin_panel() -> None:
    """Render the complete Admin Panel. Must only be called for admin users."""

    st.markdown(_ADMIN_CSS, unsafe_allow_html=True)

    # ---- Header banner ----
    admin_name = get_full_name() or get_username()
    st.markdown(
        f"""
        <div class="admin-header">
            <div class="admin-header-title">🛡️ Admin Panel</div>
            <div class="admin-header-sub">
                Population Demographics Analysis System &nbsp;·&nbsp;
                Signed in as <strong>{admin_name}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Stats cards ----
    stats = get_user_stats()
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(_stat_card("Total Users", stats["total"]), unsafe_allow_html=True)
    with c2:
        st.markdown(_stat_card("Active", stats["active"], "accounts enabled"), unsafe_allow_html=True)
    with c3:
        st.markdown(_stat_card("Inactive", stats["inactive"], "accounts disabled"), unsafe_allow_html=True)
    with c4:
        st.markdown(_stat_card("Admins", stats["admins"], "admin accounts"), unsafe_allow_html=True)
    with c5:
        st.markdown(_stat_card("Normal Users", stats["normal"], "regular accounts"), unsafe_allow_html=True)

    st.markdown("---")

    # ---- User management table ----
    st.markdown('<div class="admin-section">👥 Registered Users</div>', unsafe_allow_html=True)

    users = get_all_users()
    if not users:
        st.info("No users registered yet.")
        return

    # Build a display DataFrame
    rows = []
    for u in users:
        rows.append({
            "ID":           u["id"],
            "Full Name":    u["full_name"],
            "Username":     u["username"],
            "Email":        u["email"],
            "Role":         u["role"].capitalize(),
            "Status":       "Active" if u["is_active"] else "Inactive",
            "Registered":   u["created_at"][:10],   # date only
        })
    df = pd.DataFrame(rows)

    # ---- Filters ----
    col_f1, col_f2, col_f3 = st.columns([1.2, 1.2, 2])
    with col_f1:
        role_filter = st.selectbox(
            "Filter by Role",
            ["All", "Admin", "User"],
            key="admin_filter_role",
        )
    with col_f2:
        status_filter = st.selectbox(
            "Filter by Status",
            ["All", "Active", "Inactive"],
            key="admin_filter_status",
        )
    with col_f3:
        search_term = st.text_input(
            "Search by name, username or email",
            placeholder="Type to search…",
            key="admin_search",
        )

    # Apply filters
    view = df.copy()
    if role_filter != "All":
        view = view[view["Role"] == role_filter]
    if status_filter != "All":
        view = view[view["Status"] == status_filter]
    if search_term.strip():
        term = search_term.strip().lower()
        view = view[
            view["Full Name"].str.lower().str.contains(term, na=False)
            | view["Username"].str.lower().str.contains(term, na=False)
            | view["Email"].str.lower().str.contains(term, na=False)
        ]

    st.caption(f"Showing {len(view)} of {len(df)} users")
    st.dataframe(
        view,
        use_container_width=True,
        hide_index=True,
        height=min(400, 56 + 36 * len(view)),
    )

    # ---- Download user report ----
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download User Report (CSV)",
        data=csv_bytes,
        file_name="user_report.csv",
        mime="text/csv",
        key="admin_download_users",
    )

    st.markdown("---")

    # ---- Activate / Deactivate section ----
    st.markdown('<div class="admin-section">⚙️ Manage User Account</div>', unsafe_allow_html=True)

    # Build a list of non-admin users (admins cannot deactivate other admins here
    # to prevent accidental lockout; they can still see them in the table)
    manageable = [u for u in users if u["role"] == "user"]

    if not manageable:
        st.info("No normal user accounts to manage.")
    else:
        user_options = {
            f"{u['full_name']} (@{u['username']}) — {'✅ Active' if u['is_active'] else '❌ Inactive'}": u
            for u in manageable
        }
        selected_label = st.selectbox(
            "Select a user to manage",
            list(user_options.keys()),
            key="admin_select_user",
        )
        selected_user = user_options[selected_label]

        col_act, col_deact, col_info = st.columns([1, 1, 2])
        with col_act:
            if st.button(
                "✅ Activate Account",
                use_container_width=True,
                key="admin_activate_btn",
                disabled=bool(selected_user["is_active"]),
            ):
                set_user_active(selected_user["id"], True)
                st.success(f"✅ Account **{selected_user['username']}** has been activated.")
                st.rerun()

        with col_deact:
            if st.button(
                "🚫 Deactivate Account",
                use_container_width=True,
                key="admin_deactivate_btn",
                type="primary",
                disabled=not bool(selected_user["is_active"]),
            ):
                set_user_active(selected_user["id"], False)
                st.warning(f"🚫 Account **{selected_user['username']}** has been deactivated.")
                st.rerun()

        with col_info:
            u = selected_user
            st.markdown(
                f"""
                <div style="background:#f8fafc;border:1px solid #e5e7eb;border-radius:8px;
                            padding:12px 14px;font-size:12.5px;line-height:1.8;margin-top:4px;">
                    <strong>Name:</strong> {u['full_name']}<br>
                    <strong>Username:</strong> @{u['username']}<br>
                    <strong>Email:</strong> {u['email']}<br>
                    <strong>Registered:</strong> {u['created_at'][:10]}<br>
                    <strong>Status:</strong> {'<span style="color:#166534">Active</span>'
                                              if u['is_active']
                                              else '<span style="color:#991b1b">Inactive</span>'}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ---- Recent registrations ---- (last 5)
    st.markdown('<div class="admin-section">🕐 Recent Registrations</div>', unsafe_allow_html=True)
    recent_df = df.head(5)[["Full Name", "Username", "Email", "Role", "Status", "Registered"]]
    st.dataframe(recent_df, use_container_width=True, hide_index=True)
