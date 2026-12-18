"""
report_generator.py
-------------------
Generates downloadable reports from the demographic analysis.

Provides:
  - Excel report (multi-sheet) using openpyxl (always available)
  - CSV summary pack
  - Excel report
  - CSV summary
"""

from __future__ import annotations

import io
import datetime
import pandas as pd
import numpy as np

from utils.data_processor import (
    COL_AGE, COL_GENDER, COL_INCOME, COL_EDUCATION,
    COL_EMPLOYMENT, COL_REGION, COL_AGE_GROUP,
    dataframe_to_csv_bytes,
)

# ---------------------------------------------------------------------------
# Excel Report
# ---------------------------------------------------------------------------

def generate_excel_report(
    df: pd.DataFrame,
    full_stats: dict,
    issues: list[dict],
    story: dict[str, str],
    insights: list[dict],
) -> bytes:
    """
    Generate a multi-sheet Excel report.
    Returns bytes suitable for st.download_button.
    """
    buf = io.BytesIO()

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        # ---- Sheet 1: Dataset Overview ----
        overview_rows = [
            ("Report Generated", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("Total Records", len(df)),
            ("Columns", ", ".join(df.columns.tolist())),
        ]
        inc_desc = full_stats.get("income_descriptive", {})
        age_desc = full_stats.get("age_descriptive", {})

        if age_desc:
            overview_rows += [
                ("", ""),
                ("--- AGE STATISTICS ---", ""),
                ("Mean Age",    age_desc.get("mean", "—")),
                ("Median Age",  age_desc.get("median", "—")),
                ("Mode Age",    age_desc.get("mode", "—")),
                ("Std Dev Age", age_desc.get("std", "—")),
                ("Min Age",     age_desc.get("min", "—")),
                ("Max Age",     age_desc.get("max", "—")),
                ("Age Range",   age_desc.get("range", "—")),
                ("Q1 Age",      age_desc.get("q1", "—")),
                ("Q3 Age",      age_desc.get("q3", "—")),
            ]

        if inc_desc:
            overview_rows += [
                ("", ""),
                ("--- INCOME STATISTICS ---", ""),
                ("Mean Income",    inc_desc.get("mean", "—")),
                ("Median Income",  inc_desc.get("median", "—")),
                ("Mode Income",    inc_desc.get("mode", "—")),
                ("Std Dev Income", inc_desc.get("std", "—")),
                ("Variance",       inc_desc.get("variance", "—")),
                ("Min Income",     inc_desc.get("min", "—")),
                ("Max Income",     inc_desc.get("max", "—")),
                ("Income Range",   inc_desc.get("range", "—")),
                ("Q1 Income",      inc_desc.get("q1", "—")),
                ("Q3 Income",      inc_desc.get("q3", "—")),
                ("IQR Income",     inc_desc.get("iqr", "—")),
                ("P10 Income",     inc_desc.get("p10", "—")),
                ("P90 Income",     inc_desc.get("p90", "—")),
                ("Skewness",       inc_desc.get("skewness", "—")),
                ("Kurtosis",       inc_desc.get("kurtosis", "—")),
            ]

        pd.DataFrame(overview_rows, columns=["Metric", "Value"]).to_excel(
            writer, sheet_name="Overview", index=False
        )

        # ---- Sheet 2: Income by Age Group ----
        inc_by_ag = full_stats.get("income_by_age_group", pd.DataFrame())
        if not inc_by_ag.empty:
            inc_by_ag.to_excel(writer, sheet_name="Income by Age Group", index=False)

        # ---- Sheet 3: Income by Gender ----
        inc_by_g = full_stats.get("income_by_gender", pd.DataFrame())
        if not inc_by_g.empty:
            inc_by_g.to_excel(writer, sheet_name="Income by Gender", index=False)

        # ---- Sheet 4: Income by Education ----
        inc_by_edu = full_stats.get("income_by_education", pd.DataFrame())
        if not inc_by_edu.empty:
            inc_by_edu.to_excel(writer, sheet_name="Income by Education", index=False)

        # ---- Sheet 5: Income by Employment ----
        inc_by_emp = full_stats.get("income_by_employment", pd.DataFrame())
        if not inc_by_emp.empty:
            inc_by_emp.to_excel(writer, sheet_name="Income by Employment", index=False)

        # ---- Sheet 6: Age Group Analysis ----
        age_grp_tbl = full_stats.get("age_group_table", pd.DataFrame())
        if not age_grp_tbl.empty:
            age_grp_tbl.to_excel(writer, sheet_name="Age Group Analysis", index=False)

        # ---- Sheet 7: Income Frequency Distribution ----
        freq_df = full_stats.get("income_freq_df", pd.DataFrame())
        if not freq_df.empty:
            freq_df.to_excel(writer, sheet_name="Income Frequency", index=False)

        # ---- Sheet 8: Social & Economic Issues ----
        if issues:
            issue_rows = []
            for iss in issues:
                issue_rows.append({
                    "Issue Name":           iss["name"],
                    "Severity":             iss["severity"].capitalize(),
                    "Statistical Evidence": iss["evidence"],
                    "Affected Count":       iss["affected_count"],
                    "Affected %":           iss["affected_pct"],
                    "Most Affected Group":  iss["most_affected_group"],
                    "Explanation":          iss["explanation"],
                    "Suggested Solutions":  "; ".join(iss.get("suggested_solutions", [])),
                })
            pd.DataFrame(issue_rows).to_excel(writer, sheet_name="Issues", index=False)

        # ---- Sheet 9: Insights ----
        if insights:
            insight_rows = [{
                "Title":           ins["title"],
                "Finding":         ins["finding"].replace("**", ""),
                "Evidence":        ins["evidence"],
                "Affected Group":  ins["affected_group"],
                "Recommendation":  ins["recommendation"],
            } for ins in insights]
            pd.DataFrame(insight_rows).to_excel(writer, sheet_name="Insights", index=False)

        # ---- Sheet 10: Story ----
        story_rows = [
            ("A. Population Overview",   story.get("population", "")),
            ("B. Economic Situation",    story.get("economic", "")),
            ("C. Education Situation",   story.get("education", "")),
            ("D. Employment Situation",  story.get("employment", "")),
            ("E. Major Problems",        story.get("problems", "")),
            ("F. Most Affected Groups",  story.get("affected", "")),
            ("G. Suggested Solutions",   story.get("solutions", "")),
            ("H. Final Conclusion",      story.get("conclusion", "")),
        ]
        pd.DataFrame(story_rows, columns=["Section", "Content"]).to_excel(
            writer, sheet_name="Data Story", index=False
        )

        # ---- Sheet 11: Cleaned Data ----
        df.head(5000).to_excel(writer, sheet_name="Cleaned Data", index=False)

    return buf.getvalue()


# ---------------------------------------------------------------------------
# CSV Summary Pack (zip of multiple CSVs)
# ---------------------------------------------------------------------------

def generate_csv_summary(
    df: pd.DataFrame,
    full_stats: dict,
    issues: list[dict],
) -> bytes:
    """
    Returns a single CSV containing the age-group income analysis table.
    (For a full zip pack, use generate_excel_report instead.)
    """
    frames = []

    for key, label in [
        ("income_by_age_group", "income_by_age_group"),
        ("income_by_gender",    "income_by_gender"),
        ("income_by_education", "income_by_education"),
        ("age_group_table",     "age_group_analysis"),
        ("income_freq_df",      "income_frequency"),
    ]:
        tbl = full_stats.get(key, pd.DataFrame())
        if isinstance(tbl, pd.DataFrame) and not tbl.empty:
            tbl = tbl.copy()
            tbl.insert(0, "Analysis", label)
            frames.append(tbl)

    if frames:
        combined = pd.concat(frames, axis=0, ignore_index=True)
        return dataframe_to_csv_bytes(combined)

    return dataframe_to_csv_bytes(df.head(1000))


