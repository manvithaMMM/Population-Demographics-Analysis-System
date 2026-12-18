
"""
app.py
------
Main entry point for the Population Demographics Statistical Analysis
and Decision Support System.

Page routing (mutually exclusive):
  1. Not logged in + page == 'login'    → render_login_page()
  2. Not logged in + page == 'register' → render_register_page()
  3. Logged in + admin clicks panel     → render_admin_panel()
  4. Logged in                          → full analytics dashboard

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import io

# ---------------------------------------------------------------------------
# Page config — MUST be the very first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Demographics Statistical Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Auth & DB bootstrap
# ---------------------------------------------------------------------------
from database import init_db
from auth import (
    init_session, is_logged_in, is_admin,
    get_full_name, get_username, get_role,
    get_current_page, logout_user, go_to_page,
)
from login_page import render_login_page
from register_page import render_register_page
from admin_panel import render_admin_panel

init_db()
init_session()

# ---------------------------------------------------------------------------
# Routing: unauthenticated users
# ---------------------------------------------------------------------------
if not is_logged_in():
    page = get_current_page()
    if page == "register":
        render_register_page()
    else:
        render_login_page()
    st.stop()

# ---------------------------------------------------------------------------
# From here: user is authenticated
# ---------------------------------------------------------------------------
from utils.components import (
    inject_css, section_header, render_summary_cards,
    render_data_quality_panel, render_insights,
    render_data_table, render_regional_table, render_welcome,
)
from utils.data_processor import (
    load_dataset, clean_dataset, validate_columns,
    get_data_quality_report, apply_filters,
    compute_summary_stats, compute_regional_stats,
    REQUIRED_COLUMNS,
    COL_AGE, COL_GENDER, COL_INCOME, COL_EDUCATION,
    COL_EMPLOYMENT, COL_REGION, COL_AGE_GROUP,
)
from utils.visualizations import (
    # Original
    plot_gender_pie, plot_age_group_bar,
    plot_income_distribution, plot_income_by_region,
    plot_education_distribution, plot_employment_distribution,
    plot_regional_comparison, plot_age_income_scatter,
    plot_education_employment_heatmap, plot_income_by_education,
    plot_gender_by_region, plot_age_pyramid,
    # New statistical charts
    plot_income_histogram_bins, plot_avg_income_by_age_group,
    plot_median_income_by_age_group, plot_income_boxplot_by_age_group,
    plot_employment_rate_by_age_group, plot_income_by_gender_bar,
    plot_gender_employment_comparison, plot_unemployment_reasons,
    plot_income_vs_education_scatter, plot_correlation_heatmap,
    plot_income_frequency_bar, plot_income_by_employment_bar,
)
from utils.machine_learning import (
    SKLEARN_AVAILABLE, SPLIT_OPTIONS, REGRESSION_MODELS, CLASSIFICATION_MODELS,
    PROBLEM_REGRESSION, PROBLEM_CLASSIFICATION, METRIC_EXPLANATIONS,
    classify_columns, split_data, train_and_evaluate, compare_models,
    get_feature_importance, generate_ml_insights,
    plot_actual_vs_predicted, plot_confusion_matrix,
    plot_feature_importance, plot_model_comparison, plot_error_distribution,
)
from utils.sample_data import generate_sample_dataframe
from utils.stats_engine import compute_full_stats, descriptive_stats
from utils.problem_identifier import identify_problems
from utils.story_generator import generate_story, generate_insights


inject_css()

# ---------------------------------------------------------------------------
# Session state — data keys
# ---------------------------------------------------------------------------
for key in ["df_clean", "df_raw", "quality", "full_stats", "issues", "story", "insights"]:
    if key not in st.session_state:
        st.session_state[key] = None
if "show_admin_panel" not in st.session_state:
    st.session_state["show_admin_panel"] = False


# ===========================================================================
# SIDEBAR
# ===========================================================================
with st.sidebar:
    full_name = get_full_name() or get_username()
    role      = get_role()
    role_badge_color = "#7c5cd8" if role == "admin" else "#3b82f6"
    role_label       = "Administrator" if role == "admin" else "User"

    st.markdown(
        f"""
        <div style="background:#f0f7ff;border:1px solid #bfdbfe;border-radius:10px;
                    padding:14px 16px 12px 16px;margin-bottom:10px;">
            <div style="font-size:11px;color:#57606a;text-transform:uppercase;
                        letter-spacing:0.06em;margin-bottom:4px;">Signed in as</div>
            <div style="font-size:15px;font-weight:700;color:#1e3a5f;
                        margin-bottom:5px;">👤 {full_name}</div>
            <span style="background:{role_badge_color};color:#fff;
                         padding:2px 10px;border-radius:12px;
                         font-size:11px;font-weight:600;">
                {role_label}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_admin():
        if st.session_state["show_admin_panel"]:
            if st.button("📊 Back to Dashboard", use_container_width=True, key="btn_goto_dashboard"):
                st.session_state["show_admin_panel"] = False
                st.rerun()
        else:
            if st.button("🛡️ Admin Panel", use_container_width=True, key="btn_goto_admin"):
                st.session_state["show_admin_panel"] = True
                st.rerun()

    if st.button("🚪 Logout", use_container_width=True, key="sidebar_logout_btn"):
        logout_user()
        st.rerun()

    st.divider()

    st.markdown(
        """
        <div style="text-align:center; padding:8px 0 16px 0;">
            <div style="font-size:32px;">📊</div>
            <div style="font-size:15px; font-weight:700; color:#1f2328;">
                Demographics Analysis
            </div>
            <div style="font-size:11px; color:#57606a;">Statistical Decision Support System</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    if not st.session_state["show_admin_panel"]:
        st.markdown("### 📂 Data Source")
        uploaded_file = st.file_uploader(
            "Upload CSV or Excel",
            type=["csv", "xlsx", "xls"],
            help="Upload your demographic dataset.",
        )
        use_sample = st.button(
            "🎲 Use Sample Dataset",
            help="Generate a realistic synthetic dataset of 2 000 records.",
            use_container_width=True,
            key="sidebar_sample_btn",
        )
        st.divider()
    else:
        uploaded_file = None
        use_sample    = False

    filters_placeholder = st.empty()


# ===========================================================================
# ADMIN PANEL VIEW
# ===========================================================================
if st.session_state["show_admin_panel"]:
    if not is_admin():
        st.error("🚫 Access denied.")
        st.stop()
    render_admin_panel()
    st.stop()


# ===========================================================================
# ANALYTICS DASHBOARD — data loading
# ===========================================================================

@st.cache_data(show_spinner=False)
def _process_upload(file_bytes: bytes, file_name: str):
    buf = io.BytesIO(file_bytes)
    buf.name = file_name
    raw_df   = load_dataset(buf)
    clean_df = clean_dataset(raw_df)
    quality  = get_data_quality_report(raw_df, clean_df)
    return raw_df, clean_df, quality


@st.cache_data(show_spinner=False)
def _process_sample():
    raw_df   = generate_sample_dataframe(n=2000)
    clean_df = clean_dataset(raw_df)
    quality  = get_data_quality_report(raw_df, clean_df)
    return raw_df, clean_df, quality


if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    with st.spinner("Loading and cleaning dataset…"):
        try:
            raw_df, clean_df, quality = _process_upload(file_bytes, uploaded_file.name)
            st.session_state.update({
                "df_raw": raw_df, "df_clean": clean_df, "quality": quality,
                "full_stats": None, "issues": None, "story": None, "insights": None,
            })
        except ValueError as exc:
            st.error(str(exc))

if use_sample:
    with st.spinner("Generating sample dataset…"):
        raw_df, clean_df, quality = _process_sample()
        st.session_state.update({
            "df_raw": raw_df, "df_clean": clean_df, "quality": quality,
            "full_stats": None, "issues": None, "story": None, "insights": None,
        })
    st.success("Sample dataset loaded successfully!")

df_clean = st.session_state.get("df_clean")
df_raw   = st.session_state.get("df_raw")
quality  = st.session_state.get("quality")

if df_clean is None:
    render_welcome()
    st.stop()

# ---------------------------------------------------------------------------
# Validate required columns
# ---------------------------------------------------------------------------
valid, missing_cols = validate_columns(df_clean)
if not valid:
    st.error(
        f"The dataset is missing required columns: **{', '.join(missing_cols)}**.\n\n"
        "Please ensure your file contains these columns (or accepted aliases)."
    )
    render_welcome()
    st.stop()


# ===========================================================================
# SIDEBAR FILTERS
# ===========================================================================
with filters_placeholder.container():
    st.markdown("### 🔧 Filters")

    age_min, age_max = 0, 130
    if COL_AGE in df_clean.columns:
        age_valid = df_clean[COL_AGE].dropna()
        if not age_valid.empty:
            age_min, age_max = int(age_valid.min()), int(age_valid.max())
    age_range = st.slider("Age Range", min_value=age_min, max_value=age_max,
                          value=(age_min, age_max), step=1)

    genders_available = []
    if COL_GENDER in df_clean.columns:
        genders_available = sorted(df_clean[COL_GENDER].dropna().unique().tolist())
    selected_genders = st.multiselect("Gender", options=genders_available, default=genders_available)

    inc_min, inc_max = 0.0, 1_000_000.0
    if COL_INCOME in df_clean.columns:
        inc_valid = df_clean[COL_INCOME].dropna()
        if not inc_valid.empty:
            inc_min, inc_max = float(inc_valid.min()), float(inc_valid.max())
    income_range = st.slider("Income Range", min_value=inc_min, max_value=inc_max,
                              value=(inc_min, inc_max), format="%.0f")

    regions_available = []
    if COL_REGION in df_clean.columns:
        regions_available = sorted(df_clean[COL_REGION].dropna().unique().tolist())
    selected_regions = st.multiselect("Region", options=regions_available, default=regions_available)

    st.divider()
    st.caption(f"Records loaded: **{len(df_clean):,}**")


# ---------------------------------------------------------------------------
# Apply filters
# ---------------------------------------------------------------------------
df_filtered = apply_filters(
    df_clean,
    age_range=age_range,
    genders=selected_genders if selected_genders else None,
    income_range=income_range,
    regions=selected_regions if selected_regions else None,
)

if df_filtered.empty:
    st.warning("⚠️ No records match the current filters.")
    st.stop()

stats       = compute_summary_stats(df_filtered)
regional_df = compute_regional_stats(df_filtered)

# ---------------------------------------------------------------------------
# Compute advanced stats (cached in session state keyed by df identity)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _compute_advanced(df_bytes: bytes):
    """Cache advanced statistics computation."""
    import pickle
    df = pickle.loads(df_bytes)
    full_stats = compute_full_stats(df)
    issues     = identify_problems(df)
    story      = generate_story(df, issues)
    insights   = generate_insights(df, full_stats)
    return full_stats, issues, story, insights


# Use a stable cache key based on filtered data
_cache_key = hash(pd.util.hash_pandas_object(df_filtered).sum())
if st.session_state.get("_cache_key") != _cache_key or st.session_state.get("full_stats") is None:
    with st.spinner("Running statistical analysis…"):
        import pickle
        full_stats, issues, story, insights = _compute_advanced(
            pickle.dumps(df_filtered)
        )
        st.session_state.update({
            "full_stats": full_stats,
            "issues": issues,
            "story": story,
            "insights": insights,
            "_cache_key": _cache_key,
        })

full_stats = st.session_state["full_stats"]
issues     = st.session_state["issues"]
story      = st.session_state["story"]
insights   = st.session_state["insights"]


# ===========================================================================
# DASHBOARD HEADER
# ===========================================================================
st.markdown(
    '<div class="dash-title">📊 Population Demographics Statistical Analysis</div>'
    '<div class="dash-subtitle">Decision Support System · '
    'All statistics computed from the uploaded dataset</div>',
    unsafe_allow_html=True,
)

if len(df_filtered) < len(df_clean):
    st.info(
        f"🔍 Showing **{len(df_filtered):,}** filtered records "
        f"out of **{len(df_clean):,}** total."
    )

render_summary_cards(stats)
st.divider()


# ===========================================================================
# TABS
# ===========================================================================
(
    tab_overview, tab_stats, tab_gender, tab_age, tab_income,
    tab_age_income, tab_education, tab_employment, tab_issues,
    tab_story, tab_ai_insights, tab_region, tab_ml,tab_data, tab_quality,
) = st.tabs([
    "🏠 Overview",
    "📐 Statistics",
    "⚧ Gender",
    "🎂 Age",
    "💰 Income",
    "📊 Age–Income",
    "🎓 Education",
    "💼 Employment",
    "⚠️ Issues",
    "📖 Data Story",
    "💡 AI Insights",
    "🗺️ Region",
    "🤖 ML Lab",
    "📋 Data",
    "🔍 Quality",
])


# ===========================================================================
# TAB: Overview
# ===========================================================================
with tab_overview:
    section_header("Population at a Glance")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Gender Distribution**")
        gender_dist = stats.get("gender_distribution")
        if gender_dist is not None and not gender_dist.empty:
            st.plotly_chart(plot_gender_pie(gender_dist), use_container_width=True,
                            key="overview_gender_pie")
        else:
            st.info("No gender data available.")

    with col_right:
        st.markdown("**Population by Age Group**")
        age_grp_dist = stats.get("age_group_distribution")
        if age_grp_dist is not None and not age_grp_dist.empty:
            st.plotly_chart(plot_age_group_bar(age_grp_dist), use_container_width=True,
                            key="overview_age_group_bar")
        else:
            st.info("No age group data available.")

    st.markdown("---")
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Employment Status**")
        emp_dist = stats.get("employment_distribution")
        if emp_dist is not None and not emp_dist.empty:
            st.plotly_chart(plot_employment_distribution(emp_dist),
                            use_container_width=True, key="overview_employment_donut")
        else:
            st.info("No employment data available.")

    with col4:
        st.markdown("**Education Level Distribution**")
        edu_dist = stats.get("education_distribution")
        if edu_dist is not None and not edu_dist.empty:
            st.plotly_chart(plot_education_distribution(edu_dist),
                            use_container_width=True, key="overview_education_bar")
        else:
            st.info("No education data available.")

    st.markdown("---")
    render_insights(stats, df_filtered)


# ===========================================================================
# TAB: Statistics
# ===========================================================================
with tab_stats:
    section_header("Descriptive Statistics")

    # --- Age Statistics ---
    age_desc = full_stats.get("age_descriptive", {})
    if age_desc and age_desc.get("count", 0) > 0:
        st.markdown("#### 🎂 Age Statistics")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Mean Age",   f"{age_desc['mean']} yrs")
        a2.metric("Median Age", f"{age_desc['median']} yrs")
        a3.metric("Mode Age",   f"{age_desc.get('mode', '—')} yrs")
        a4.metric("Std Dev",    f"{age_desc['std']} yrs")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Min Age",   f"{age_desc['min']} yrs")
        b2.metric("Max Age",   f"{age_desc['max']} yrs")
        b3.metric("Range",     f"{age_desc['range']} yrs")
        b4.metric("IQR",       f"{age_desc['iqr']} yrs")
        st.caption(
            f"Q1 = {age_desc['q1']} | Q3 = {age_desc['q3']} | "
            f"P10 = {age_desc['p10']} | P90 = {age_desc['p90']} | "
            f"Skewness = {age_desc['skewness']} | Kurtosis = {age_desc['kurtosis']}"
        )
        st.markdown(
            f"> **Interpretation:** The mean age ({age_desc['mean']} years) and "
            f"median age ({age_desc['median']} years) are "
            + ("close, suggesting a symmetrical age distribution." if abs(age_desc['mean'] - age_desc['median']) < 2
               else "different, suggesting the age distribution is skewed.")
        )
    else:
        st.info("Age data not available.")

    st.markdown("---")

    # --- Income Statistics ---
    inc_desc = full_stats.get("income_descriptive", {})
    if inc_desc and inc_desc.get("count", 0) > 0:
        st.markdown("#### 💰 Income Statistics")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean Income",   f"{inc_desc['mean']:,.0f}")
        c2.metric("Median Income", f"{inc_desc['median']:,.0f}")
        c3.metric("Mode Income",   f"{inc_desc.get('mode', 0):,.0f}" if inc_desc.get('mode') else "—")
        c4.metric("Std Deviation", f"{inc_desc['std']:,.0f}")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Min Income",  f"{inc_desc['min']:,.0f}")
        d2.metric("Max Income",  f"{inc_desc['max']:,.0f}")
        d3.metric("Range",       f"{inc_desc['range']:,.0f}")
        d4.metric("Variance",    f"{inc_desc['variance']:,.0f}")
        st.caption(
            f"Q1 = {inc_desc['q1']:,.0f} | Q3 = {inc_desc['q3']:,.0f} | "
            f"IQR = {inc_desc['iqr']:,.0f} | "
            f"P10 = {inc_desc['p10']:,.0f} | P90 = {inc_desc['p90']:,.0f} | "
            f"Skewness = {inc_desc['skewness']} | Kurtosis = {inc_desc['kurtosis']}"
        )
        mean_i, med_i = inc_desc['mean'], inc_desc['median']
        if mean_i > 1.5 * med_i:
            st.warning(
                f"⚠️ **Income inequality signal:** Mean ({mean_i:,.0f}) is "
                f"{round(mean_i/max(med_i,1), 2)}× the median ({med_i:,.0f}). "
                "A small number of high earners are pulling the average up."
            )
        else:
            st.info(
                f"ℹ️ Mean ({mean_i:,.0f}) and median ({med_i:,.0f}) are relatively close, "
                "suggesting a balanced income distribution."
            )
    else:
        st.info("Income data not available.")

    st.markdown("---")

    # --- Income by age group table ---
    ag_inc = full_stats.get("income_by_age_group", pd.DataFrame())
    if not ag_inc.empty:
        st.markdown("#### 📊 Income Statistics by Age Group")
        st.dataframe(ag_inc, use_container_width=True, hide_index=True,
                     column_config={
                         "Mean Income":   st.column_config.NumberColumn(format="%.0f"),
                         "Median Income": st.column_config.NumberColumn(format="%.0f"),
                         "Mode Income":   st.column_config.NumberColumn(format="%.0f"),
                         "Min Income":    st.column_config.NumberColumn(format="%.0f"),
                         "Max Income":    st.column_config.NumberColumn(format="%.0f"),
                     })
        top_avg = ag_inc.sort_values("Mean Income", ascending=False).iloc[0]
        top_med = ag_inc.sort_values("Median Income", ascending=False).iloc[0]
        st.markdown(
            f'<div class="insight-box"><p>'
            f'🏆 <b>Highest average income:</b> {top_avg["Group"]} '
            f'(Mean = {top_avg["Mean Income"]:,.0f}, n = {top_avg["Count"]:,})<br>'
            f'🏆 <b>Highest median income:</b> {top_med["Group"]} '
            f'(Median = {top_med["Median Income"]:,.0f})'
            f'</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # --- Income by gender table ---
    gd_inc = full_stats.get("income_by_gender", pd.DataFrame())
    if not gd_inc.empty:
        st.markdown("#### ⚧ Income Statistics by Gender")
        st.dataframe(gd_inc, use_container_width=True, hide_index=True,
                     column_config={
                         "Mean Income":   st.column_config.NumberColumn(format="%.0f"),
                         "Median Income": st.column_config.NumberColumn(format="%.0f"),
                     })

    st.markdown("---")

    # --- Income by education table ---
    edu_inc = full_stats.get("income_by_education", pd.DataFrame())
    if not edu_inc.empty:
        st.markdown("#### 🎓 Income Statistics by Education Level")
        st.dataframe(edu_inc, use_container_width=True, hide_index=True,
                     column_config={
                         "Mean Income":   st.column_config.NumberColumn(format="%.0f"),
                         "Median Income": st.column_config.NumberColumn(format="%.0f"),
                     })

    st.markdown("---")

    # --- Income frequency distribution ---
    inc_freq = full_stats.get("income_freq_df", pd.DataFrame())
    if not inc_freq.empty:
        section_header("Income Frequency Distribution Table")
        st.dataframe(inc_freq, use_container_width=True, hide_index=True)
        st.plotly_chart(
            plot_income_frequency_bar(inc_freq),
            use_container_width=True,
            key="stats_freq_bar",
        )

    # --- Correlation heatmap ---
    st.markdown("---")
    section_header("Correlation Heatmap")
    st.pyplot(plot_correlation_heatmap(df_filtered), use_container_width=True)
    st.caption(
        "Values range from -1 (strong negative correlation) to +1 (strong positive correlation). "
        "Values near 0 indicate little or no linear relationship."
    )


# ===========================================================================
# TAB: Gender
# ===========================================================================
with tab_gender:
    section_header("Gender Distribution Analysis")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Gender Breakdown (Overall)**")
        gender_dist = stats.get("gender_distribution")
        if gender_dist is not None:
            st.plotly_chart(plot_gender_pie(gender_dist),
                            use_container_width=True, key="gender_tab_pie")
            gdf = pd.DataFrame({
                "Gender":    gender_dist.index,
                "Count":     gender_dist.values,
                "Share (%)": (gender_dist.values / gender_dist.sum() * 100).round(1),
            })
            st.dataframe(gdf, use_container_width=True, hide_index=True)
        else:
            st.info("Gender data not available.")

    with col2:
        st.markdown("**Gender by Region**")
        st.plotly_chart(plot_gender_by_region(df_filtered),
                        use_container_width=True, key="gender_tab_by_region")

    st.markdown("---")
    section_header("Population Pyramid")
    st.pyplot(plot_age_pyramid(df_filtered), use_container_width=True)

    st.markdown("---")
    section_header("Gender vs Employment Status")
    st.plotly_chart(plot_gender_employment_comparison(df_filtered),
                    use_container_width=True, key="gender_tab_employment")
    st.caption(
        "Each bar shows the percentage of each employment status category within that gender group. "
        "Stacked to 100% for fair cross-gender comparison."
    )

    st.markdown("---")
    section_header("Income by Gender (Mean vs Median)")
    gd_inc = full_stats.get("income_by_gender", pd.DataFrame())
    if not gd_inc.empty:
        st.plotly_chart(plot_income_by_gender_bar(gd_inc),
                        use_container_width=True, key="gender_tab_income_bar")
        st.caption(
            "⚠️ The mean and median may differ when the income distribution is skewed. "
            "Median is a more robust measure of typical income. "
            "These are observed differences — correlation does not establish causation."
        )
        # Gender stats table
        gender_analysis = full_stats.get("gender_analysis", {})
        emp_by_gender = gender_analysis.get("employment_rate_by_gender", pd.Series(dtype=float))
        if isinstance(emp_by_gender, pd.Series) and not emp_by_gender.empty:
            st.markdown("**Employment Rate by Gender**")
            er_df = emp_by_gender.reset_index()
            er_df.columns = ["Gender", "Employment Rate (%)"]
            st.dataframe(er_df, use_container_width=True, hide_index=True)
    else:
        st.info("Income by gender data not available.")


# ===========================================================================
# TAB: Age
# ===========================================================================
with tab_age:
    section_header("Age Distribution Analysis")

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown("**Population Count by Age Group**")
        age_grp_dist = stats.get("age_group_distribution")
        if age_grp_dist is not None:
            st.plotly_chart(plot_age_group_bar(age_grp_dist),
                            use_container_width=True, key="age_tab_group_bar")
        else:
            st.info("Age data not available.")

    with col2:
        st.markdown("**Age Statistics**")
        age_desc = full_stats.get("age_descriptive", {})
        if age_desc and age_desc.get("count", 0) > 0:
            st.metric("Mean Age",   f"{age_desc['mean']} yrs")
            st.metric("Median Age", f"{age_desc['median']} yrs")
            st.metric("Mode Age",   f"{age_desc.get('mode', '—')} yrs")
            st.metric("Std Dev",    f"{age_desc['std']} yrs")
            st.metric("Range",      f"{int(age_desc['min'])}–{int(age_desc['max'])} yrs")
        else:
            st.info("No age data.")

    st.markdown("---")
    section_header("Age vs. Income Relationship")
    st.plotly_chart(plot_age_income_scatter(df_filtered),
                    use_container_width=True, key="age_tab_income_scatter")
    st.caption(
        "Each point represents an individual. The LOWESS trend line shows the smoothed "
        "income trajectory by age. Up to 5,000 points are shown for readability. "
        "Correlation does not imply causation."
    )

    # Age group table
    st.markdown("---")
    section_header("Age Group Analysis Table")
    ag_tbl = full_stats.get("age_group_table", pd.DataFrame())
    if not ag_tbl.empty:
        st.dataframe(ag_tbl, use_container_width=True, hide_index=True,
                     column_config={
                         "Mean Income":        st.column_config.NumberColumn(format="%.0f"),
                         "Median Income":      st.column_config.NumberColumn(format="%.0f"),
                         "Employment Rate %":  st.column_config.NumberColumn(format="%.1f"),
                         "Unemployment Rate %": st.column_config.NumberColumn(format="%.1f"),
                     })
    else:
        st.info("Age group analysis not available.")


# ===========================================================================
# TAB: Income
# ===========================================================================
with tab_income:
    section_header("Income Distribution Analysis")

    if COL_INCOME in df_filtered.columns:
        inc_data = df_filtered[COL_INCOME].dropna()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Min Income",    f"{inc_data.min():,.0f}")
        m2.metric("Median Income", f"{inc_data.median():,.0f}")
        m3.metric("Mean Income",   f"{inc_data.mean():,.0f}")
        m4.metric("Max Income",    f"{inc_data.max():,.0f}")

    st.markdown("---")
    st.markdown("**Income Distribution (Histogram + KDE by Gender)**")
    st.pyplot(plot_income_distribution(df_filtered), use_container_width=True)
    st.caption(
        "Dashed line = median | Dotted line = mean. "
        "When the mean > median, the distribution is right-skewed (long upper tail)."
    )

    st.markdown("---")
    section_header("Income Distribution Histogram (Bin View)")
    bin_edges = full_stats.get("income_bin_edges", [])
    st.plotly_chart(
        plot_income_histogram_bins(df_filtered, bin_edges=bin_edges),
        use_container_width=True,
        key="income_tab_histogram_bins",
    )

    st.markdown("---")
    section_header("Income Frequency Distribution Table")
    inc_freq = full_stats.get("income_freq_df", pd.DataFrame())
    if not inc_freq.empty:
        st.dataframe(inc_freq, use_container_width=True, hide_index=True)
        st.caption("Red bar = most common income range. n = number of people in that range.")

    st.markdown("---")
    section_header("Income Distribution by Region")
    st.plotly_chart(plot_income_by_region(df_filtered),
                    use_container_width=True, key="income_tab_by_region")

    st.markdown("---")
    section_header("Income by Education Level")
    st.plotly_chart(plot_income_by_education(df_filtered),
                    use_container_width=True, key="income_tab_by_education")
    st.caption(
        "Each violin shows the full income distribution for that education level. "
        "The inner box shows the interquartile range (Q1–Q3)."
    )

    st.markdown("---")
    section_header("Income by Employment Status")
    emp_inc_df = full_stats.get("income_by_employment", pd.DataFrame())
    st.plotly_chart(
        plot_income_by_employment_bar(emp_inc_df),
        use_container_width=True,
        key="income_tab_by_employment",
    )

    if COL_INCOME in df_filtered.columns:
        with st.expander("📊 Income Quantile Breakdown"):
            inc_valid = df_filtered[COL_INCOME].dropna()
            quantiles = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
            qtable = pd.DataFrame({
                "Percentile":  [f"P{int(q*100)}" for q in quantiles],
                "Income":      [f"{inc_valid.quantile(q):,.0f}" for q in quantiles],
            })
            st.dataframe(qtable, use_container_width=True, hide_index=True)


# ===========================================================================
# TAB: Age–Income Analysis
# ===========================================================================
with tab_age_income:
    section_header("Age Group vs. Income Analysis")

    ag_inc = full_stats.get("income_by_age_group", pd.DataFrame())

    if not ag_inc.empty:
        # Identify key groups
        top_avg = ag_inc.sort_values("Mean Income", ascending=False).iloc[0]
        top_med = ag_inc.sort_values("Median Income", ascending=False).iloc[0]
        bot_avg = ag_inc.sort_values("Mean Income", ascending=False).iloc[-1]

        st.markdown(
            f'<div class="insight-box"><p>'
            f'📊 <b>Highest Average Income:</b> The <b>{top_avg["Group"]}</b> age group '
            f'has the highest average (mean) income of <b>{top_avg["Mean Income"]:,.0f}</b> '
            f'(sample: {top_avg["Count"]:,} people). This may indicate stronger earning '
            f'capacity, occupational seniority, or other factors associated with this age bracket. '
            f'<br><br>'
            f'📈 <b>Highest Median Income:</b> The <b>{top_med["Group"]}</b> age group '
            f'has the highest median income of <b>{top_med["Median Income"]:,.0f}</b>. '
            f'The median is a more robust measure as it is not affected by extreme earners.'
            f'</p></div>',
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_avg_income_by_age_group(ag_inc),
                            use_container_width=True, key="age_inc_avg_bar")
            st.caption(
                f"Red bar = highest average income group ({top_avg['Group']}). "
                "Mean income is influenced by high earners."
            )
        with col2:
            st.plotly_chart(plot_median_income_by_age_group(ag_inc),
                            use_container_width=True, key="age_inc_med_bar")
            st.caption(
                f"Purple bar = highest median income group ({top_med['Group']}). "
                "Median is a more reliable central measure."
            )

        st.markdown("---")
        section_header("Income Box Plot by Age Group")
        st.plotly_chart(plot_income_boxplot_by_age_group(df_filtered),
                        use_container_width=True, key="age_inc_boxplot")
        st.caption(
            "Each box shows: Q1 (25th percentile), Median (50th), Q3 (75th). "
            "The diamond shows the mean. Whiskers extend to 1.5× IQR. Points beyond are outliers."
        )

        st.markdown("---")
        section_header("Age Group Analysis Summary Table")
        ag_tbl = full_stats.get("age_group_table", pd.DataFrame())
        if not ag_tbl.empty:
            st.dataframe(ag_tbl, use_container_width=True, hide_index=True,
                         column_config={
                             "Mean Income":        st.column_config.NumberColumn(format="%.0f"),
                             "Median Income":      st.column_config.NumberColumn(format="%.0f"),
                             "Employment Rate %":  st.column_config.NumberColumn(format="%.1f"),
                             "Unemployment Rate %": st.column_config.NumberColumn(format="%.1f"),
                         })
    else:
        st.info("Age group income analysis requires both Age and Income columns.")

    st.markdown("---")
    section_header("Employment & Unemployment Rate by Age Group")
    emp_analysis = full_stats.get("employment_analysis", {})
    emp_by_age = emp_analysis.get("employment_by_age_group", pd.DataFrame())
    if isinstance(emp_by_age, pd.DataFrame) and not emp_by_age.empty:
        st.plotly_chart(
            plot_employment_rate_by_age_group(emp_by_age),
            use_container_width=True,
            key="age_inc_emp_rate",
        )
        # Identify highest unemployment age group
        try:
            hi_unemp = emp_by_age.dropna(subset=["Unemployment Rate %"])\
                                 .sort_values("Unemployment Rate %", ascending=False)\
                                 .iloc[0]
            st.markdown(
                f'<div class="warning-box"><p>'
                f'⚠️ The <b>{hi_unemp["Age Group"]}</b> age group has the highest unemployment rate '
                f'at <b>{hi_unemp["Unemployment Rate %"]}%</b> ({int(hi_unemp["Count"]):,} people). '
                f'This may indicate barriers to employment specific to this age group.'
                f'</p></div>',
                unsafe_allow_html=True,
            )
        except (IndexError, KeyError):
            pass
    else:
        st.info("Employment by age group data not available.")


# ===========================================================================
# TAB: Education
# ===========================================================================
with tab_education:
    section_header("Education Level Analysis")

    edu_dist = stats.get("education_distribution")
    col1, col2 = st.columns([1.5, 1])
    with col1:
        st.markdown("**Education Level Distribution**")
        if edu_dist is not None:
            st.plotly_chart(plot_education_distribution(edu_dist),
                            use_container_width=True, key="education_tab_bar")
        else:
            st.info("No education data.")

    with col2:
        st.markdown("**Education Breakdown Table**")
        if edu_dist is not None:
            edu_df = pd.DataFrame({
                "Education Level": edu_dist.index,
                "Count":           edu_dist.values,
                "Share (%)":       (edu_dist.values / edu_dist.sum() * 100).round(1),
            }).sort_values("Count", ascending=False)
            st.dataframe(edu_df, use_container_width=True, hide_index=True, height=400)
        else:
            st.info("No education data.")

    st.markdown("---")
    section_header("Income vs. Education Level")
    st.plotly_chart(plot_income_vs_education_scatter(df_filtered),
                    use_container_width=True, key="edu_tab_income_scatter")
    st.caption(
        "Each dot represents one individual. Groups are ordered by median income (left = lowest). "
        "This shows associations, not causal relationships."
    )

    st.markdown("---")
    section_header("Education × Employment Heatmap")
    st.pyplot(plot_education_employment_heatmap(df_filtered), use_container_width=True)
    st.caption("Shows the count of individuals per Education Level and Employment Status combination.")

    # Education income table
    st.markdown("---")
    section_header("Income Statistics by Education Level")
    edu_inc = full_stats.get("income_by_education", pd.DataFrame())
    if not edu_inc.empty:
        st.dataframe(edu_inc, use_container_width=True, hide_index=True,
                     column_config={
                         "Mean Income":   st.column_config.NumberColumn(format="%.0f"),
                         "Median Income": st.column_config.NumberColumn(format="%.0f"),
                     })
        top_e = edu_inc.iloc[0]
        bot_e = edu_inc.iloc[-1]
        st.markdown(
            f'<div class="insight-box"><p>'
            f'🎓 <b>Highest median income</b> associated with: <b>{top_e["Group"]}</b> '
            f'({top_e["Median Income"]:,.0f}, n={top_e["Count"]:,})<br>'
            f'📉 <b>Lowest median income</b> associated with: <b>{bot_e["Group"]}</b> '
            f'({bot_e["Median Income"]:,.0f}, n={bot_e["Count"]:,})<br>'
            f'<i>Note: This is an observed association. Other factors such as age, occupation, '
            f'and region may also contribute to income differences.</i>'
            f'</p></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("Education income data not available.")


# ===========================================================================
# TAB: Employment
# ===========================================================================
with tab_employment:
    section_header("Employment and Unemployment Analysis")

    emp_analysis = full_stats.get("employment_analysis", {})

    # Summary metrics
    if emp_analysis:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Total Employed",   f"{emp_analysis.get('employed_count', 0):,}")
        e2.metric("Employment Rate",  f"{emp_analysis.get('employment_pct', 0)}%")
        e3.metric("Total Unemployed", f"{emp_analysis.get('unemployed_count', 0):,}")
        e4.metric("Unemployment Rate", f"{emp_analysis.get('unemployment_pct', 0)}%")

    st.markdown("---")
    col1, col2 = st.columns([1, 1.5])
    with col1:
        st.markdown("**Employment Status Distribution**")
        emp_dist = stats.get("employment_distribution")
        if emp_dist is not None:
            st.plotly_chart(plot_employment_distribution(emp_dist),
                            use_container_width=True, key="employment_tab_donut")
        else:
            st.info("No employment data.")

    with col2:
        st.markdown("**Employment Status Breakdown**")
        if emp_dist is not None:
            emp_df = pd.DataFrame({
                "Status":    emp_dist.index,
                "Count":     emp_dist.values,
                "Share (%)": (emp_dist.values / emp_dist.sum() * 100).round(1),
            }).sort_values("Count", ascending=False)
            st.dataframe(emp_df, use_container_width=True, hide_index=True, height=350)
        else:
            st.info("No employment data.")

    st.markdown("---")
    section_header("Employment by Age Group")
    emp_by_age = emp_analysis.get("employment_by_age_group", pd.DataFrame())
    if isinstance(emp_by_age, pd.DataFrame) and not emp_by_age.empty:
        st.plotly_chart(plot_employment_rate_by_age_group(emp_by_age),
                        use_container_width=True, key="employment_tab_age_bar")
    else:
        st.info("Employment by age group data not available.")

    st.markdown("---")
    section_header("Employment by Gender")
    st.plotly_chart(plot_gender_employment_comparison(df_filtered),
                    use_container_width=True, key="employment_tab_gender")

    st.markdown("---")
    section_header("Employment vs. Education Heatmap")
    st.pyplot(plot_education_employment_heatmap(df_filtered), use_container_width=True)

    # Unemployment reasons
    st.markdown("---")
    section_header("Unemployment Reasons")
    if emp_analysis.get("has_unemployment_reason"):
        reasons = emp_analysis.get("unemployment_reasons", pd.Series(dtype=float))
        reason_col = emp_analysis.get("unemployment_reason_col", "")
        st.info(f"ℹ️ Unemployment reason column detected: **{reason_col}**")
        st.plotly_chart(plot_unemployment_reasons(reasons),
                        use_container_width=True, key="employment_tab_reasons")
        if not reasons.empty:
            top_reason = reasons.idxmax()
            st.markdown(
                f'<div class="warning-box"><p>'
                f'🔴 The most frequently reported unemployment reason is <b>{top_reason}</b> '
                f'({reasons.max():,} cases, {round(100*reasons.max()/reasons.sum(),1)}%). '
                f'This should be prioritised in policy interventions.'
                f'</p></div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="warning-box"><p>'
            '⚠️ <b>Unemployment reasons are not available in the uploaded dataset.</b><br>'
            'The dataset does not contain a column recording reasons for unemployment. '
            'Therefore, specific causes cannot be determined from this data alone.<br><br>'
            '<b>Hypothesis (requires validation):</b> Based on the correlation between '
            'education level, age group, and unemployment rate observed in this dataset, '
            'factors such as skill gaps, educational attainment, or age-related barriers '
            'may be contributing to unemployment. These are <i>hypotheses only</i> '
            'and require dedicated survey data to confirm.<br><br>'
            '<b>Recommendation:</b> Collect unemployment reason data in future surveys '
            'to enable more targeted interventions.'
            '</p></div>',
            unsafe_allow_html=True,
        )

    # Income by employment
    st.markdown("---")
    section_header("Income Comparison by Employment Status")
    emp_inc_df = full_stats.get("income_by_employment", pd.DataFrame())
    if not emp_inc_df.empty:
        st.plotly_chart(plot_income_by_employment_bar(emp_inc_df),
                        use_container_width=True, key="employment_tab_income_bar")

    # Regional employment
    if not regional_df.empty and "Employment Rate%" in regional_df.columns:
        st.markdown("---")
        section_header("Employment Rate by Region")
        import plotly.express as px
        fig_emp_region = px.bar(
            regional_df.sort_values("Employment Rate%", ascending=False),
            x="Region",
            y="Employment Rate%",
            color="Employment Rate%",
            color_continuous_scale="Blues",
            template="plotly_white",
            labels={"Employment Rate%": "Employment Rate (%)"},
        )
        fig_emp_region.update_layout(
            height=400,
            paper_bgcolor="#ffffff",
            plot_bgcolor="#f0f4f8",
            showlegend=False,
            margin=dict(t=50, b=60, l=60, r=20),
            coloraxis_showscale=False,
            title=dict(text="Employment Rate by Region", font=dict(size=14), x=0.5),
        )
        st.plotly_chart(fig_emp_region, use_container_width=True,
                        key="employment_tab_region_bar")


# ===========================================================================
# TAB: Social & Economic Issues
# ===========================================================================
with tab_issues:
    section_header("⚠️ Social and Economic Issues Identified")

    if not issues:
        st.success(
            "✅ No significant social or economic issues were identified based on "
            "the statistical thresholds applied to this dataset. Continue monitoring "
            "demographic trends and collect more granular data for deeper analysis."
        )
    else:
        total_people = len(df_filtered)
        n_high   = sum(1 for i in issues if i.get("severity") == "high")
        n_medium = sum(1 for i in issues if i.get("severity") == "medium")
        n_low    = sum(1 for i in issues if i.get("severity") == "low")

        st.markdown(
            f'<div class="insight-box"><p>'
            f'📊 <b>{len(issues)} issue(s) identified</b> from the uploaded dataset of '
            f'<b>{total_people:,}</b> individuals — '
            f'🔴 <b>{n_high} high severity</b> | 🟡 <b>{n_medium} medium</b> | 🟢 <b>{n_low} low</b>. '
            f'All findings are based on observed statistics. Correlation does not imply causation.'
            f'</p></div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")

        for i, issue in enumerate(issues, 1):
            sev = issue.get("severity", "low")
            sev_color = "#fef2f2" if sev == "high" else "#fffbeb" if sev == "medium" else "#f0fdf4"
            border_color = "#fca5a5" if sev == "high" else "#fcd34d" if sev == "medium" else "#86efac"
            sev_icon  = "🔴" if sev == "high" else "🟡" if sev == "medium" else "🟢"
            sev_label = sev.capitalize()

            with st.expander(
                f"{sev_icon} **Issue {i}: {issue['name']}** — Severity: {sev_label} | "
                f"Affected: {issue['affected_count']:,} ({issue['affected_pct']}%)",
                expanded=(sev == "high"),
            ):
                st.markdown(f"**📋 Issue Name:** {issue['name']}")
                st.markdown(f"**🔢 Statistical Evidence:**  \n{issue['evidence']}")

                col_a, col_b = st.columns(2)
                col_a.metric("People Affected",   f"{issue['affected_count']:,}")
                col_b.metric("Percentage",        f"{issue['affected_pct']}%")

                st.markdown(f"**👥 Most Affected Group:** {issue['most_affected_group']}")
                st.markdown(f"**💬 Explanation:**  \n{issue['explanation']}")
                st.markdown("**✅ Suggested Solutions:**")
                for sol in issue.get("suggested_solutions", []):
                    st.markdown(f"- {sol}")


# ===========================================================================
# TAB: Data Story
# ===========================================================================
with tab_story:
    section_header("📖 Demographic Data Story")

    if not story:
        st.info("Story will generate automatically once a dataset is loaded.")
    else:
        sections = [
            ("A. Population Overview",   story.get("population", ""),   "🌍"),
            ("B. Economic Situation",    story.get("economic", ""),     "💰"),
            ("C. Education Situation",   story.get("education", ""),    "🎓"),
            ("D. Employment Situation",  story.get("employment", ""),   "💼"),
            ("E. Major Problems Identified", story.get("problems", ""), "⚠️"),
            ("F. Most Affected Groups",  story.get("affected", ""),     "👥"),
            ("G. Suggested Solutions",   story.get("solutions", ""),    "✅"),
            ("H. Final Conclusion",      story.get("conclusion", ""),   "📌"),
        ]

        for title, content, icon in sections:
            st.markdown(f"### {icon} {title}")
            if content:
                # Render markdown in content
                st.markdown(content)
            else:
                st.info("Not enough data to generate this section.")
            st.markdown("---")


# ===========================================================================
# TAB: AI Insights
# ===========================================================================
with tab_ai_insights:
    section_header("💡 AI-Based Insights and Recommendations")

    st.markdown(
        '<div class="insight-box"><p>'
        'ℹ️ <b>About these insights:</b> All findings below are generated algorithmically '
        'from the uploaded dataset using statistical analysis. No external AI API is used. '
        'Findings describe observed patterns — they do not establish causal relationships. '
        'Sample sizes are shown alongside each result.'
        '</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    if not insights:
        st.info("No insights generated. Upload a dataset to begin.")
    else:
        for i, ins in enumerate(insights):
            with st.expander(f"💡 {ins['title']}", expanded=(i < 3)):
                st.markdown(f"**🔍 Finding:** {ins['finding']}")
                st.markdown(f"**📊 Evidence:** `{ins['evidence']}`")
                st.markdown(f"**👥 Affected Group:** {ins['affected_group']}")
                st.markdown(
                    f'<div class="insight-box"><p>'
                    f'✅ <b>Recommendation:</b> {ins["recommendation"]}'
                    f'</p></div>',
                    unsafe_allow_html=True,
                )


# ===========================================================================
# TAB: Region
# ===========================================================================
with tab_region:
    section_header("Regional Demographic Comparison")

    st.markdown("**Population & Median Income by Region**")
    st.plotly_chart(plot_regional_comparison(regional_df),
                    use_container_width=True, key="region_tab_comparison")

    st.markdown("---")
    st.markdown("**Gender Distribution by Region**")
    st.plotly_chart(plot_gender_by_region(df_filtered),
                    use_container_width=True, key="region_tab_gender_by_region")

    st.markdown("---")
    render_regional_table(regional_df)




# ===========================================================================
# TAB: Data
# ===========================================================================
with tab_data:
    render_data_table(df_filtered)


# ===========================================================================
# TAB: Quality
# ===========================================================================
with tab_quality:
    if quality:
        render_data_quality_panel(quality)
    else:
        st.info("No quality report available.")

    if df_raw is not None and df_clean is not None:
        st.markdown("---")
        section_header("Raw vs. Cleaned Data Comparison")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Raw Data** — {len(df_raw):,} rows × {df_raw.shape[1]} columns")
            st.dataframe(df_raw.head(100), use_container_width=True, height=320)
        with c2:
            st.markdown(
                f"**Cleaned Data** — {len(df_clean):,} rows × {df_clean.shape[1]} columns"
            )
            st.dataframe(df_clean.head(100), use_container_width=True, height=320)


# ===========================================================================
# TAB: Machine Learning Lab
# ===========================================================================
with tab_ml:
    section_header("🤖 Machine Learning Lab")

    if not SKLEARN_AVAILABLE:
        st.error(
            "scikit-learn is not installed. Install it with:  \n"
            "`pip install scikit-learn`"
        )
        st.stop()

    st.markdown(
        '<div class="insight-box"><p>'
        'ℹ️ <b>About the ML Lab:</b> Train machine learning models on the uploaded dataset, '
        'evaluate their performance on a held-out test set, and explore feature importance. '
        'All preprocessing is performed inside a pipeline — test data is never seen during training '
        '(no data leakage). Results describe statistical patterns, not causal relationships.'
        '</p></div>',
        unsafe_allow_html=True,
    )

    # ---- Classify available columns ----
    col_classes = classify_columns(df_filtered)

    st.markdown("---")
    # =========================================================================
    # CONFIGURATION PANEL
    # =========================================================================
    section_header("⚙️ Configuration")

    cfg_col1, cfg_col2, cfg_col3 = st.columns(3)

    with cfg_col1:
        st.markdown("**Problem Type**")
        problem_type = st.radio(
            "Select problem type",
            options=[PROBLEM_REGRESSION, PROBLEM_CLASSIFICATION],
            format_func=lambda x: "📈 Regression (predict a number)" if x == PROBLEM_REGRESSION
                                  else "🏷️ Classification (predict a category)",
            key="ml_problem_type",
            label_visibility="collapsed",
        )

    with cfg_col2:
        st.markdown("**Train-Test Split**")
        split_label = st.selectbox(
            "Split ratio",
            options=list(SPLIT_OPTIONS.keys()),
            index=0,
            key="ml_split_label",
            label_visibility="collapsed",
        )
        test_size = SPLIT_OPTIONS[split_label]

    with cfg_col3:
        st.markdown("**Random State**")
        random_state = st.number_input(
            "Random state (for reproducibility)",
            min_value=0, max_value=9999, value=42, step=1,
            key="ml_random_state",
            label_visibility="collapsed",
        )

    st.markdown("---")

    # =========================================================================
    # TARGET VARIABLE SELECTION
    # =========================================================================
    section_header("🎯 Target Variable")

    if problem_type == PROBLEM_REGRESSION:
        target_options = col_classes["regression_targets"]
        help_txt = "Select a continuous numeric column to predict."
    else:
        target_options = col_classes["classification_targets"]
        help_txt = "Select a categorical or low-cardinality column to classify."

    if not target_options:
        st.warning(
            f"No suitable target columns found for **{problem_type}**. "
            "For regression, the dataset needs a continuous numeric column with >10 unique values. "
            "For classification, a column with 2–20 unique values is required."
        )
        st.stop()

    target_col = st.selectbox(
        "Target variable (what the model will predict)",
        options=target_options,
        key="ml_target_col",
        help=help_txt,
    )

    # Show target distribution
    if target_col in df_filtered.columns:
        tc1, tc2 = st.columns([1, 2])
        with tc1:
            n_valid   = df_filtered[target_col].dropna().shape[0]
            n_missing = df_filtered[target_col].isna().sum()
            n_unique  = df_filtered[target_col].nunique()
            st.metric("Valid Records",  f"{n_valid:,}")
            st.metric("Missing Values", f"{n_missing:,}")
            st.metric("Unique Values",  f"{n_unique:,}")
        with tc2:
            if problem_type == PROBLEM_REGRESSION:
                target_data = df_filtered[target_col].dropna()
                st.caption(
                    f"Min: {target_data.min():,.2f} | "
                    f"Mean: {target_data.mean():,.2f} | "
                    f"Median: {target_data.median():,.2f} | "
                    f"Max: {target_data.max():,.2f}"
                )
            else:
                dist = df_filtered[target_col].value_counts()
                dist_df = pd.DataFrame({
                    "Value": dist.index,
                    "Count": dist.values,
                    "%":     (dist.values / dist.sum() * 100).round(1),
                })
                st.dataframe(dist_df, use_container_width=True, hide_index=True, height=180)

    st.markdown("---")

    # =========================================================================
    # FEATURE SELECTION
    # =========================================================================
    section_header("📋 Feature Selection")

    all_available = [c for c in df_filtered.columns if c != target_col]
    default_features = [
        c for c in all_available
        if c not in [target_col]
    ][:8]  # Pre-select up to 8

    selected_features = st.multiselect(
        "Select input features (the variables the model will use to predict the target)",
        options=all_available,
        default=default_features,
        key="ml_features",
    )

    if not selected_features:
        st.warning("Please select at least one feature.")
        st.stop()

    # Show feature summary
    feat_col1, feat_col2 = st.columns(2)
    with feat_col1:
        num_feats = [f for f in selected_features if f in col_classes["numeric"]]
        st.info(f"**{len(num_feats)}** numeric feature(s): {', '.join(num_feats) if num_feats else 'none'}")
    with feat_col2:
        cat_feats = [f for f in selected_features if f in col_classes["categorical"]]
        st.info(f"**{len(cat_feats)}** categorical feature(s): {', '.join(cat_feats) if cat_feats else 'none'}")

    st.markdown("---")

    # =========================================================================
    # MODEL SELECTION
    # =========================================================================
    section_header("🧠 Model Selection")

    if problem_type == PROBLEM_REGRESSION:
        model_options = REGRESSION_MODELS
    else:
        model_options = CLASSIFICATION_MODELS

    selected_model_label = st.selectbox(
        "Choose a model to train",
        options=list(model_options.keys()),
        key="ml_model_label",
    )
    selected_model_key = model_options[selected_model_label]

    # Show split info
    total_valid = df_filtered.dropna(subset=[target_col]).shape[0]
    n_train_est = int(total_valid * (1 - test_size))
    n_test_est  = total_valid - n_train_est

    mi1, mi2, mi3, mi4 = st.columns(4)
    mi1.metric("Total Valid Records", f"{total_valid:,}")
    mi2.metric("Training Records",    f"{n_train_est:,} ({round(100*(1-test_size))}%)")
    mi3.metric("Testing Records",     f"{n_test_est:,} ({round(100*test_size)}%)")
    mi4.metric("Split Ratio",         split_label.split("/")[0].strip())

    st.markdown("---")

    # =========================================================================
    # TRAIN MODEL
    # =========================================================================
    section_header("🚀 Train and Evaluate")

    # Use session state to avoid re-training on every Streamlit rerun
    ml_config_key = f"{target_col}_{','.join(sorted(selected_features))}_{selected_model_key}_{problem_type}_{test_size}_{random_state}"
    if "ml_config_key" not in st.session_state:
        st.session_state["ml_config_key"] = None
    if "ml_result" not in st.session_state:
        st.session_state["ml_result"] = None
    if "ml_comparison" not in st.session_state:
        st.session_state["ml_comparison"] = None

    train_btn = st.button(
        f"🏋️ Train  {selected_model_label}",
        use_container_width=True,
        key="ml_train_button",
        type="primary",
    )

    if train_btn or (st.session_state["ml_config_key"] != ml_config_key and
                     st.session_state["ml_result"] is not None):
        with st.spinner(f"Training {selected_model_label}…"):
            try:
                use_stratify = (problem_type == PROBLEM_CLASSIFICATION)
                X_train, X_test, y_train, y_test = split_data(
                    df_filtered, selected_features, target_col,
                    test_size=test_size, random_state=random_state,
                    stratify=use_stratify,
                )
                result = train_and_evaluate(
                    X_train, X_test, y_train, y_test,
                    selected_model_key, problem_type, random_state,
                )
                result["split_label"] = split_label
                st.session_state["ml_result"]     = result
                st.session_state["ml_config_key"] = ml_config_key
                st.session_state["ml_comparison"] = None  # Reset comparison on new train
                st.success(f"✅ {selected_model_label} trained and evaluated successfully!")
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                import traceback
                st.code(traceback.format_exc())

    result = st.session_state.get("ml_result")

    if result is None:
        st.info("👆 Configure the options above and click **Train** to begin.")
        st.stop()

    if "error" in result:
        st.error(f"Model error: {result['error']}")
        st.stop()

    # =========================================================================
    # EVALUATION METRICS
    # =========================================================================
    st.markdown("---")
    section_header("📊 Evaluation Results (Test Set)")

    model_name = selected_model_label
    n_train = result["n_train"]
    n_test  = result["n_test"]

    st.caption(
        f"Model: **{model_name}** | Target: **{target_col}** | "
        f"Features: {len(selected_features)} | "
        f"Train: {n_train:,} records | Test: {n_test:,} records"
    )

    if problem_type == PROBLEM_REGRESSION:
        rm1, rm2, rm3, rm4 = st.columns(4)
        rm1.metric("MAE",   f"{result['MAE']:,.2f}")
        rm2.metric("MSE",   f"{result['MSE']:,.2f}")
        rm3.metric("RMSE",  f"{result['RMSE']:,.2f}")
        rm4.metric("R²",    f"{result['R2']:.4f}")

        # Metric explanations
        with st.expander("ℹ️ What do these metrics mean?"):
            for key in ["MAE", "RMSE", "R2"]:
                st.markdown(METRIC_EXPLANATIONS[key])

        # R² interpretation
        r2 = result["R2"]
        if r2 > 0.75:
            st.success(f"✅ R² = {r2:.4f} — Strong predictive performance.")
        elif r2 > 0.50:
            st.info(f"ℹ️ R² = {r2:.4f} — Moderate fit. The model explains ~{round(r2*100)}% of variance.")
        elif r2 > 0:
            st.warning(f"⚠️ R² = {r2:.4f} — Weak fit. Only {round(r2*100)}% of variance explained.")
        else:
            st.error(f"🔴 R² = {r2:.4f} — Model performs worse than predicting the mean.")

    else:  # classification
        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric("Accuracy",   f"{result['Accuracy']:.4f}")
        cm2.metric("Precision",  f"{result['Precision']:.4f}")
        cm3.metric("Recall",     f"{result['Recall']:.4f}")
        cm4.metric("F1-score",   f"{result['F1']:.4f}")

        with st.expander("ℹ️ What do these metrics mean?"):
            for key in ["Accuracy", "Precision", "Recall", "F1"]:
                st.markdown(METRIC_EXPLANATIONS[key])

        acc = result["Accuracy"]
        if acc > 0.80:
            st.success(f"✅ Accuracy = {acc:.4f} — Strong classification performance.")
        elif acc > 0.65:
            st.info(f"ℹ️ Accuracy = {acc:.4f} — Moderate classification accuracy.")
        else:
            st.warning(f"⚠️ Accuracy = {acc:.4f} — Weak classification accuracy. Review features and class balance.")

    # =========================================================================
    # VISUALIZATIONS
    # =========================================================================
    st.markdown("---")
    section_header("📈 Prediction Visualizations")

    if problem_type == PROBLEM_REGRESSION:
        v1, v2 = st.columns(2)
        with v1:
            st.markdown("**Actual vs. Predicted**")
            st.plotly_chart(
                plot_actual_vs_predicted(result, target_col),
                use_container_width=True,
                key="ml_actual_vs_pred",
            )
            st.caption(
                "Points on the dashed line = perfect prediction. "
                "Colour indicates prediction error (blue = under-predict, red = over-predict). "
                "Tight clustering along the line = good model fit."
            )
        with v2:
            st.markdown("**Prediction Error Distribution**")
            st.plotly_chart(
                plot_error_distribution(result),
                use_container_width=True,
                key="ml_error_dist",
            )
            st.caption(
                "Errors centred near zero indicate unbiased predictions. "
                "Skewed distribution = systematic over- or under-prediction."
            )
    else:
        st.markdown("**Confusion Matrix**")
        st.plotly_chart(
            plot_confusion_matrix(result),
            use_container_width=True,
            key="ml_confusion_matrix",
        )
        st.caption(
            "Rows = actual labels. Columns = predicted labels. "
            "Diagonal = correct predictions. Off-diagonal = misclassifications. "
            "Percentage shown is row-normalised (% of actual class)."
        )

    # =========================================================================
    # FEATURE IMPORTANCE
    # =========================================================================
    st.markdown("---")
    section_header("🔍 Feature Importance")

    importance_df = get_feature_importance(result)
    if not importance_df.empty:
        st.plotly_chart(
            plot_feature_importance(importance_df, model_name),
            use_container_width=True,
            key="ml_feature_importance",
        )
        st.caption(
            "⚠️ Feature importance shows which variables contributed most to this model's predictions. "
            "It does **not** prove that those variables cause the outcome. "
            "Results depend on the features selected and the model type."
        )
        with st.expander("📋 Feature Importance Table"):
            st.dataframe(importance_df, use_container_width=True, hide_index=True,
                         column_config={
                             "Importance": st.column_config.NumberColumn(format="%.4f")
                         })
    else:
        st.info("Feature importance is not available for this model type.")

    # =========================================================================
    # ML INSIGHTS
    # =========================================================================
    st.markdown("---")
    section_header("💡 ML Insights and Recommendations")

    ml_insights = generate_ml_insights(result, importance_df, target_col)
    for ins in ml_insights:
        with st.expander(f"💡 {ins['title']}", expanded=True):
            st.markdown(f"**🔍 Finding:** {ins['finding']}")
            st.markdown(f"**📊 Evidence:** `{ins['evidence']}`")
            st.markdown(
                f'<div class="insight-box"><p>'
                f'✅ <b>Recommendation:</b> {ins["recommendation"]}'
                f'</p></div>',
                unsafe_allow_html=True,
            )

    # =========================================================================
    # MODEL COMPARISON
    # =========================================================================
    st.markdown("---")
    section_header("⚖️ Model Comparison")

    compare_btn = st.button(
        "🔄 Compare All Models",
        use_container_width=False,
        key="ml_compare_button",
    )

    if compare_btn:
        with st.spinner("Training all models for comparison…"):
            try:
                use_stratify = (problem_type == PROBLEM_CLASSIFICATION)
                X_train_c, X_test_c, y_train_c, y_test_c = split_data(
                    df_filtered, selected_features, target_col,
                    test_size=test_size, random_state=random_state,
                    stratify=use_stratify,
                )
                comparison = compare_models(
                    X_train_c, X_test_c, y_train_c, y_test_c,
                    problem_type, random_state,
                )
                st.session_state["ml_comparison"] = comparison
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")

    comparison = st.session_state.get("ml_comparison")

    if comparison:
        # Best model highlight
        valid_comp = [r for r in comparison if "error" not in r]
        if valid_comp:
            best = valid_comp[0]  # Already sorted by primary metric
            primary_metric = "R²" if problem_type == PROBLEM_REGRESSION else "F1-score"
            primary_val    = best.get("R2", best.get("F1", 0))
            st.markdown(
                f'<div class="insight-box"><p>'
                f'🏆 <b>Best model:</b> <b>{best["model_label"]}</b> — '
                f'{primary_metric} = <b>{primary_val:.4f}</b> on the test set.'
                f'</p></div>',
                unsafe_allow_html=True,
            )

        st.plotly_chart(
            plot_model_comparison(comparison, problem_type),
            use_container_width=True,
            key="ml_model_comparison_chart",
        )

        # Comparison table
        with st.expander("📋 Detailed Comparison Table"):
            if problem_type == PROBLEM_REGRESSION:
                comp_rows = [
                    {
                        "Model":  r["model_label"],
                        "MAE":    r.get("MAE", "—"),
                        "RMSE":   r.get("RMSE", "—"),
                        "R²":     r.get("R2", "—"),
                        "Status": "Error: " + r["error"] if "error" in r else "✅ OK",
                    }
                    for r in comparison
                ]
            else:
                comp_rows = [
                    {
                        "Model":     r["model_label"],
                        "Accuracy":  r.get("Accuracy", "—"),
                        "Precision": r.get("Precision", "—"),
                        "Recall":    r.get("Recall", "—"),
                        "F1-score":  r.get("F1", "—"),
                        "Status":    "Error: " + r["error"] if "error" in r else "✅ OK",
                    }
                    for r in comparison
                ]
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        st.markdown(
            '<div class="warning-box"><p>'
            '⚠️ <b>Interpretation note:</b> Model performance depends on dataset size, '
            'feature quality, class distribution, and the specific population represented. '
            'A model that performs well on this dataset may not generalise to other populations. '
            'These results do not establish causation between features and the target variable.'
            '</p></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("Click **Compare All Models** to train and compare all available models on the same train-test split.")
