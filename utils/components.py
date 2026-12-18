"""
components.py
-------------
Reusable Streamlit UI components for the Population Demographics Analysis System.
Covers metric cards, section headers, data quality panels, insights,
and the downloadable summary table.
"""

import streamlit as st
import pandas as pd
import numpy as np

from utils.data_processor import (
    COL_AGE, COL_GENDER, COL_INCOME, COL_EDUCATION,
    COL_EMPLOYMENT, COL_REGION, COL_AGE_GROUP,
    compute_summary_stats, compute_regional_stats,
    dataframe_to_csv_bytes, dataframe_to_excel_bytes,
)


# ---------------------------------------------------------------------------
# CSS injection — called once from app.py
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
/* ---- Global ---- */
html, body, [class*="css"] {
    font-family: -apple-system, "Segoe UI", system-ui, sans-serif;
}

/* ---- Metric cards ---- */
.metric-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 20px 18px 16px 18px;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    min-height: 110px;
}
.metric-card .metric-label {
    font-size: 12px;
    color: #57606a;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 6px;
}
.metric-card .metric-value {
    font-size: 28px;
    font-weight: 700;
    color: #1f2328;
    line-height: 1.1;
}
.metric-card .metric-delta {
    font-size: 12px;
    color: #57606a;
    margin-top: 4px;
}

/* ---- Section headers ---- */
.section-header {
    font-size: 17px;
    font-weight: 600;
    color: #1f2328;
    border-left: 4px solid #3b82d4;
    padding-left: 10px;
    margin: 24px 0 12px 0;
}

/* ---- Insight box ---- */
.insight-box {
    background: #f0f7ff;
    border: 1px solid #bfdbfe;
    border-radius: 8px;
    padding: 14px 16px;
    margin: 10px 0;
}
.insight-box p {
    margin: 0;
    font-size: 13.5px;
    color: #1e3a5f;
    line-height: 1.6;
}

/* ---- Warning box ---- */
.warning-box {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-radius: 8px;
    padding: 14px 16px;
    margin: 10px 0;
}
.warning-box p {
    margin: 0;
    font-size: 13.5px;
    color: #78350f;
    line-height: 1.6;
}

/* ---- Data quality pill ---- */
.quality-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
}
.quality-good  { background: #dcfce7; color: #166534; }
.quality-warn  { background: #fef9c3; color: #854d0e; }
.quality-bad   { background: #fee2e2; color: #991b1b; }

/* ---- Dashboard title ---- */
.dash-title {
    font-size: 26px;
    font-weight: 700;
    color: #1f2328;
    margin-bottom: 2px;
}
.dash-subtitle {
    font-size: 14px;
    color: #57606a;
    margin-bottom: 20px;
}
</style>
"""


def inject_css():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Section header
# ---------------------------------------------------------------------------

def section_header(title: str):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Metric card (renders HTML for a single card)
# ---------------------------------------------------------------------------

def _card_html(label: str, value: str, delta: str = "") -> str:
    delta_html = f'<div class="metric-delta">{delta}</div>' if delta else ""
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        {delta_html}
    </div>"""


def render_summary_cards(stats: dict):
    """
    Renders the top KPI metric cards row.
    Expects the dict produced by compute_summary_stats().
    """
    total  = stats.get("total_population", 0)
    male   = stats.get("male_count", 0)
    female = stats.get("female_count", 0)
    median_age = stats.get("median_age", "—")
    median_inc = stats.get("median_income", None)

    male_pct   = round(100 * male   / max(total, 1), 1)
    female_pct = round(100 * female / max(total, 1), 1)
    inc_str    = f"${median_inc:,.0f}" if median_inc is not None else "—"

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown(_card_html("Total Population", f"{total:,}"), unsafe_allow_html=True)
    with col2:
        st.markdown(_card_html("Male", f"{male:,}", f"{male_pct}% of population"), unsafe_allow_html=True)
    with col3:
        st.markdown(_card_html("Female", f"{female:,}", f"{female_pct}% of population"), unsafe_allow_html=True)
    with col4:
        st.markdown(_card_html("Median Age", str(median_age), "years"), unsafe_allow_html=True)
    with col5:
        st.markdown(_card_html("Median Income", inc_str, "per year"), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data quality panel
# ---------------------------------------------------------------------------

def render_data_quality_panel(quality: dict):
    """Displays a compact data-quality summary with pills."""
    section_header("🔍 Data Quality Report")

    total    = quality["total_records"]
    clean    = quality["clean_records"]
    dups     = quality["duplicate_rows"]
    missing  = quality["total_missing_cells"]
    pct_comp = quality["completeness_pct"]
    missing_by_col = quality.get("missing_by_column", {})

    # Determine pill class
    if pct_comp >= 95:
        pill_cls, pill_txt = "quality-good", "Excellent"
    elif pct_comp >= 80:
        pill_cls, pill_txt = "quality-warn", "Fair"
    else:
        pill_cls, pill_txt = "quality-bad", "Poor"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records",    f"{total:,}")
    col2.metric("After Dedup",      f"{clean:,}", delta=f"-{dups} duplicates" if dups else "No duplicates")
    col3.metric("Missing Cells",    f"{missing:,}")
    col4.metric("Data Completeness", f"{pct_comp}%")

    st.markdown(
        f'<span class="quality-pill {pill_cls}">Data Quality: {pill_txt}</span>',
        unsafe_allow_html=True,
    )

    if missing_by_col:
        st.markdown("**Missing values by column:**")
        mc_df = pd.DataFrame(
            {"Column": list(missing_by_col.keys()), "Missing Values": list(missing_by_col.values())}
        )
        mc_df["% of Records"] = (mc_df["Missing Values"] / max(clean, 1) * 100).round(1)
        st.dataframe(mc_df, use_container_width=True, hide_index=True)
    else:
        st.success("No missing values detected in key columns.")

    if dups > 0:
        st.warning(f"⚠️ {dups} duplicate row(s) were removed during cleaning.")


# ---------------------------------------------------------------------------
# Statistical insights panel
# ---------------------------------------------------------------------------

def render_insights(stats: dict, df: pd.DataFrame):
    """Auto-generate textual insights from the computed statistics."""
    section_header("💡 Key Insights")

    insights = []

    total = stats.get("total_population", 0)
    male  = stats.get("male_count", 0)
    female = stats.get("female_count", 0)

    # Gender imbalance
    if total > 0:
        male_pct = 100 * male / total
        female_pct = 100 * female / total
        if abs(male_pct - female_pct) > 15:
            dominant = "Male" if male > female else "Female"
            insights.append(
                f"<b>Gender Imbalance:</b> {dominant} population dominates at "
                f"{max(male_pct, female_pct):.1f}% vs {min(male_pct, female_pct):.1f}%. "
                "This may warrant targeted policy attention."
            )

    # Age
    median_age = stats.get("median_age")
    if median_age:
        if median_age < 25:
            insights.append(
                f"<b>Young Population:</b> The median age is <b>{median_age}</b> years, indicating a predominantly young demographic. "
                "Investment in education and job creation is critical."
            )
        elif median_age > 45:
            insights.append(
                f"<b>Ageing Population:</b> The median age is <b>{median_age}</b> years, suggesting an ageing demographic. "
                "Healthcare and pension systems may face increased demand."
            )
        else:
            insights.append(
                f"<b>Working-Age Population:</b> The median age is <b>{median_age}</b> years, indicating a balanced workforce-age distribution."
            )

    # Income
    median_inc = stats.get("median_income")
    mean_inc   = stats.get("mean_income")
    if median_inc and mean_inc:
        if mean_inc > 1.5 * median_inc:
            insights.append(
                f"<b>Income Inequality:</b> The mean income (${mean_inc:,.0f}) is significantly higher than "
                f"the median (${median_inc:,.0f}), indicating a right-skewed distribution with high earners pulling the average up."
            )

    # Employment
    emp_dist = stats.get("employment_distribution")
    if emp_dist is not None and not emp_dist.empty:
        total_emp = emp_dist.sum()
        employed_labels = ["Employed", "Full-Time", "Part-Time", "Self-Employed",
                           "Full Time", "Part Time"]
        employed_count = sum(emp_dist.get(l, 0) for l in employed_labels if l in emp_dist.index)
        if total_emp > 0:
            emp_rate = 100 * employed_count / total_emp
            if emp_rate < 50:
                insights.append(
                    f"<b>Low Employment Rate:</b> Only <b>{emp_rate:.1f}%</b> of the population is "
                    "currently employed. This may indicate high unemployment or a large student/retired population."
                )
            elif emp_rate > 80:
                insights.append(
                    f"<b>High Employment Rate:</b> <b>{emp_rate:.1f}%</b> of the population is employed, "
                    "reflecting a strong labour market."
                )

    # Regional diversity
    region_pop = stats.get("region_population")
    if region_pop is not None and len(region_pop) > 1:
        most_pop   = region_pop.idxmax()
        least_pop  = region_pop.idxmin()
        ratio      = round(region_pop.max() / max(region_pop.min(), 1), 1)
        insights.append(
            f"<b>Regional Disparity:</b> <b>{most_pop}</b> is the most populous region "
            f"({region_pop.max():,} people), while <b>{least_pop}</b> has the fewest "
            f"({region_pop.min():,}). The ratio is <b>{ratio}x</b>."
        )

    # Education
    edu_dist = stats.get("education_distribution")
    if edu_dist is not None and not edu_dist.empty:
        top_edu = edu_dist.idxmax()
        top_pct = round(100 * edu_dist.max() / edu_dist.sum(), 1)
        insights.append(
            f"<b>Education:</b> The most common education level is <b>{top_edu}</b>, "
            f"representing <b>{top_pct}%</b> of the population."
        )

    if not insights:
        insights.append("Upload a larger or more diverse dataset to generate deeper insights.")

    for insight in insights:
        st.markdown(
            f'<div class="insight-box"><p>• {insight}</p></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Data summary table
# ---------------------------------------------------------------------------

def render_data_table(df: pd.DataFrame):
    """Interactive paginated data table with download buttons."""
    section_header("📋 Data Summary Table")

    # Descriptive statistics
    with st.expander("📊 Descriptive Statistics", expanded=False):
        numeric_df = df.select_dtypes(include="number")
        if not numeric_df.empty:
            desc = numeric_df.describe().T
            desc.index.name = "Column"
            desc = desc.round(2)
            st.dataframe(desc, use_container_width=True)
        else:
            st.info("No numeric columns to summarise.")

    # Raw data preview
    st.markdown("**Preview (first 500 rows)**")
    preview = df.head(500)
    st.dataframe(preview, use_container_width=True, height=380)

    # Download buttons
    st.markdown("#### Download Analyzed Data")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="⬇️ Download as CSV",
            data=dataframe_to_csv_bytes(df),
            file_name="demographic_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            label="⬇️ Download as Excel",
            data=dataframe_to_excel_bytes(df),
            file_name="demographic_analysis.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Regional summary table
# ---------------------------------------------------------------------------

def render_regional_table(regional_df: pd.DataFrame):
    """Display the per-region comparison table."""
    if regional_df.empty:
        st.info("Regional data not available.")
        return

    section_header("🗺️ Regional Comparison Table")
    st.dataframe(regional_df, use_container_width=True, hide_index=True, height=350)

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="⬇️ Download Regional Report (CSV)",
            data=dataframe_to_csv_bytes(regional_df),
            file_name="regional_demographic_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            label="⬇️ Download Regional Report (Excel)",
            data=dataframe_to_excel_bytes(regional_df),
            file_name="regional_demographic_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Upload instructions / welcome screen
# ---------------------------------------------------------------------------

def render_welcome():
    """Shown when no file has been uploaded yet."""
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px;">
        <div style="font-size:56px; margin-bottom:16px;">📊</div>
        <div style="font-size:22px; font-weight:700; color:#1f2328; margin-bottom:8px;">
            Population Demographics Analysis System
        </div>
        <div style="font-size:15px; color:#57606a; max-width:520px; margin:0 auto 32px auto; line-height:1.7;">
            Upload a demographic dataset (CSV or Excel) using the sidebar to begin the analysis.
            The system will automatically clean the data, compute statistics, and generate interactive
            visualisations across population, gender, age, income, education, employment, and region.
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📋 Expected Dataset Columns", expanded=True):
        col_info = pd.DataFrame({
            "Column Name": ["Age", "Gender", "Income", "Education", "Employment", "Region"],
            "Type": ["Numeric", "Text", "Numeric", "Text", "Text", "Text"],
            "Description": [
                "Age in years (0–130)",
                "Male / Female / Other (or M/F)",
                "Annual income in USD",
                "Highest education level attained",
                "Employment status (Employed, Unemployed, etc.)",
                "Geographic region, state, district, or city",
            ],
            "Also Accepted": [
                "age, age_years, age (years)",
                "sex, gender/sex",
                "salary, annual_income, household_income",
                "education_level, educational_attainment",
                "employment_status, job_status, work_status",
                "state, province, district, city, area, location",
            ],
        })
        st.dataframe(col_info, use_container_width=True, hide_index=True)
