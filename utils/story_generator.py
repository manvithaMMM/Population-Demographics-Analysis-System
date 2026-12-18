"""
story_generator.py
------------------
Automatically generates a data-driven demographic story and AI-style insights
from the uploaded dataset.

All text is generated from actual dataset statistics — no hardcoded narratives.
Every claim is backed by a computed number from the data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.data_processor import (
    COL_AGE, COL_GENDER, COL_INCOME, COL_EDUCATION,
    COL_EMPLOYMENT, COL_REGION, COL_AGE_GROUP, AGE_LABELS,
)
from utils.stats_engine import (
    descriptive_stats, income_stats_by_group, age_group_analysis,
    _employed_mask, _unemployed_mask,
)

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _fmt_num(val, prefix: str = "", suffix: str = "", decimals: int = 0) -> str:
    """Format a number nicely; return '—' if None."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if isinstance(val, (int, np.integer)):
        return f"{prefix}{val:,}{suffix}"
    return f"{prefix}{val:,.{decimals}f}{suffix}"


def _top_n(series: pd.Series, n: int = 3) -> list[tuple]:
    """Return top-n (label, count) tuples from a value_counts Series."""
    return list(series.head(n).items())


# ---------------------------------------------------------------------------
# A. Population Overview
# ---------------------------------------------------------------------------

def _section_population(df: pd.DataFrame) -> str:
    total = len(df)
    lines = [f"The dataset contains **{total:,}** individuals."]

    if COL_GENDER in df.columns:
        gd = df[COL_GENDER].value_counts()
        parts = [f"{g}: {c:,} ({round(100*c/total,1)}%)" for g, c in gd.items()]
        lines.append("**Gender breakdown:** " + " | ".join(parts) + ".")

    if COL_AGE in df.columns:
        a = df[COL_AGE].dropna()
        lines.append(
            f"**Age profile:** Mean age = {a.mean():.1f} years, "
            f"Median age = {a.median():.1f} years, "
            f"Range = {int(a.min())}–{int(a.max())} years."
        )

    if COL_AGE_GROUP in df.columns:
        agd = df[COL_AGE_GROUP].value_counts()
        largest = agd.idxmax() if not agd.empty else "Unknown"
        lines.append(
            f"The largest age group is **{largest}** with {agd.max():,} individuals "
            f"({round(100*agd.max()/total,1)}% of the population)."
        )

    if COL_REGION in df.columns:
        rd = df[COL_REGION].value_counts()
        lines.append(
            f"The dataset covers **{len(rd)} region(s)**. "
            f"The most populated region is **{rd.idxmax()}** ({rd.max():,} people)."
        )

    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# B. Economic Situation
# ---------------------------------------------------------------------------

def _section_economic(df: pd.DataFrame) -> str:
    if COL_INCOME not in df.columns:
        return "Income data is not available in this dataset."

    inc = df[COL_INCOME].dropna()
    if inc.empty:
        return "Income column is present but contains no valid values."

    mean_inc   = inc.mean()
    median_inc = inc.median()
    std_inc    = inc.std()

    lines = [
        f"**Mean income:** {mean_inc:,.0f} | **Median income:** {median_inc:,.0f} | "
        f"**Std deviation:** {std_inc:,.0f}."
    ]

    if mean_inc > 1.5 * median_inc:
        lines.append(
            f"The mean income is **{round(mean_inc/median_inc,2)}×** the median, "
            "indicating a right-skewed distribution where high earners significantly "
            "raise the average. The median is a more representative measure of typical income."
        )
    else:
        lines.append(
            "The mean and median income are relatively close, suggesting a fairly "
            "balanced income distribution without extreme high-income outliers."
        )

    # By age group
    if COL_AGE_GROUP in df.columns:
        ag_inc = income_stats_by_group(df, COL_AGE_GROUP)
        if not ag_inc.empty:
            top_avg  = ag_inc.sort_values("Mean Income", ascending=False).iloc[0]
            top_med  = ag_inc.sort_values("Median Income", ascending=False).iloc[0]
            lines.append(
                f"**Highest average income** by age group: **{top_avg['Group']}** "
                f"({top_avg['Mean Income']:,.0f}). "
                f"**Highest median income** by age group: **{top_med['Group']}** "
                f"({top_med['Median Income']:,.0f})."
            )

    # By gender
    if COL_GENDER in df.columns:
        gd_inc = income_stats_by_group(df, COL_GENDER)
        if not gd_inc.empty:
            top_g = gd_inc.iloc[0]
            lines.append(
                f"**Highest median income by gender:** {top_g['Group']} "
                f"({top_g['Median Income']:,.0f})."
            )

    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# C. Education Situation
# ---------------------------------------------------------------------------

def _section_education(df: pd.DataFrame) -> str:
    if COL_EDUCATION not in df.columns:
        return "Education data is not available in this dataset."

    total = len(df)
    edu_counts = df[COL_EDUCATION].value_counts()
    top_edu   = edu_counts.idxmax()
    top_pct   = round(100 * edu_counts.max() / total, 1)
    n_levels  = len(edu_counts)

    LOW_EDU = {"no formal education", "primary school", "some primary",
               "no education", "none"}
    low_edu_count = int(df[COL_EDUCATION].str.lower().str.strip().isin(LOW_EDU).sum())
    low_edu_pct   = round(100 * low_edu_count / total, 1)

    lines = [
        f"The dataset contains **{n_levels} distinct education levels**. "
        f"The most common level is **{top_edu}**, representing **{top_pct}%** of the population."
    ]

    if low_edu_pct > 0:
        lines.append(
            f"**{low_edu_count:,} individuals ({low_edu_pct}%)** have no formal education "
            "or only primary schooling — the lowest educational attainment tier."
        )

    # Income by education
    if COL_INCOME in df.columns:
        edu_inc = income_stats_by_group(df, COL_EDUCATION)
        if not edu_inc.empty:
            top_edu_inc = edu_inc.iloc[0]
            bot_edu_inc = edu_inc.iloc[-1]
            lines.append(
                f"**Education–income relationship:** The highest median income is associated "
                f"with **{top_edu_inc['Group']}** ({top_edu_inc['Median Income']:,.0f}), "
                f"while **{bot_edu_inc['Group']}** has the lowest ({bot_edu_inc['Median Income']:,.0f}). "
                "This pattern is consistent with higher education being associated with higher "
                "earning potential, though other factors may also contribute."
            )

    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# D. Employment Situation
# ---------------------------------------------------------------------------

def _section_employment(df: pd.DataFrame) -> str:
    if COL_EMPLOYMENT not in df.columns:
        return "Employment data is not available in this dataset."

    total = len(df)
    emp_dist = df[COL_EMPLOYMENT].value_counts()
    emp_mask  = _employed_mask(df)
    unemp_mask = _unemployed_mask(df)

    emp_count   = int(emp_mask.sum())
    unemp_count = int(unemp_mask.sum())
    emp_pct     = round(100 * emp_count / total, 1)
    unemp_pct   = round(100 * unemp_count / total, 1)

    lines = [
        f"**Employment rate:** {emp_pct}% ({emp_count:,} individuals). "
        f"**Unemployment rate:** {unemp_pct}% ({unemp_count:,} individuals)."
    ]

    # Status breakdown
    top_statuses = emp_dist.head(4)
    status_parts = [f"{s}: {c:,} ({round(100*c/total,1)}%)" for s, c in top_statuses.items()]
    lines.append("**Employment status breakdown:** " + " | ".join(status_parts) + ".")

    # By gender
    if COL_GENDER in df.columns:
        df2 = df.copy()
        df2["_employed"] = emp_mask
        gd_emp = df2.groupby(COL_GENDER)["_employed"].mean().mul(100).round(1)
        gd_parts = [f"{g}: {r}%" for g, r in gd_emp.items()]
        lines.append("**Employment rate by gender:** " + " | ".join(gd_parts) + ".")

    # By age group
    if COL_AGE_GROUP in df.columns:
        df3 = df.copy()
        df3["_unemployed"] = unemp_mask
        unemp_by_age = df3.groupby(COL_AGE_GROUP)["_unemployed"].mean().mul(100).round(1)
        unemp_by_age = unemp_by_age.reindex(AGE_LABELS).dropna()
        if not unemp_by_age.empty:
            highest_unemp_age = unemp_by_age.idxmax()
            lines.append(
                f"The highest unemployment rate among age groups is in **{highest_unemp_age}** "
                f"at **{unemp_by_age.max()}%**."
            )

    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# E. Major Problems
# ---------------------------------------------------------------------------

def _section_problems(issues: list[dict]) -> str:
    if not issues:
        return "No significant social or economic issues were identified in this dataset based on the available variables."

    lines = [f"**{len(issues)} issue(s) were identified** from the statistical analysis:"]
    for i, issue in enumerate(issues, 1):
        sev_icon = "🔴" if issue["severity"] == "high" else "🟡" if issue["severity"] == "medium" else "🟢"
        lines.append(
            f"{sev_icon} **{i}. {issue['name']}** — {issue['evidence']}"
        )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# F. Most Affected Groups
# ---------------------------------------------------------------------------

def _section_affected(df: pd.DataFrame, issues: list[dict]) -> str:
    total = len(df)
    lines = []

    if issues:
        for issue in issues:
            lines.append(
                f"- **{issue['name']}** most affects: {issue['most_affected_group']} "
                f"({issue['affected_count']:,} people, {issue['affected_pct']}%)."
            )

    # Lowest income group
    if COL_AGE_GROUP in df.columns and COL_INCOME in df.columns:
        ag_inc = income_stats_by_group(df, COL_AGE_GROUP)
        if not ag_inc.empty:
            lowest = ag_inc.iloc[-1]
            lines.append(
                f"- **Lowest median income by age group:** {lowest['Group']} "
                f"({lowest['Median Income']:,.0f})."
            )

    if not lines:
        return "Insufficient data to identify specifically affected groups."

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# G. Suggested Solutions
# ---------------------------------------------------------------------------

def _section_solutions(issues: list[dict]) -> str:
    if not issues:
        return (
            "The dataset does not reveal significant issues. Continue monitoring "
            "demographic trends and collect more granular data for deeper analysis."
        )

    seen = set()
    solutions = []
    for issue in issues:
        for sol in issue.get("suggested_solutions", []):
            if sol not in seen:
                solutions.append(sol)
                seen.add(sol)

    return "\n".join(f"- {s}" for s in solutions[:12])


# ---------------------------------------------------------------------------
# H. Final Conclusion
# ---------------------------------------------------------------------------

def _section_conclusion(df: pd.DataFrame, issues: list[dict]) -> str:
    total = len(df)
    high_issues = [i for i in issues if i.get("severity") == "high"]
    med_issues  = [i for i in issues if i.get("severity") == "medium"]

    if COL_AGE in df.columns:
        median_age = round(float(df[COL_AGE].dropna().median()), 1)
    else:
        median_age = None

    if COL_INCOME in df.columns:
        median_inc = round(float(df[COL_INCOME].dropna().median()), 2)
    else:
        median_inc = None

    emp_pct = None
    if COL_EMPLOYMENT in df.columns:
        emp_pct = round(100 * _employed_mask(df).sum() / max(total, 1), 1)

    summary_parts = [f"This dataset covers **{total:,} individuals**."]

    if median_age:
        summary_parts.append(f"The median age of **{median_age} years** indicates a {'young' if median_age < 30 else 'working-age' if median_age < 50 else 'mature'} population profile.")

    if median_inc is not None:
        summary_parts.append(f"With a median income of **{median_inc:,.0f}**, economic conditions suggest {'limited' if median_inc < 30000 else 'moderate' if median_inc < 70000 else 'relatively strong'} earning capacity across the population.")

    if emp_pct is not None:
        summary_parts.append(f"The employment rate of **{emp_pct}%** reflects a {'strong' if emp_pct > 75 else 'moderate' if emp_pct > 55 else 'concerning'} labour market situation.")

    if high_issues:
        names = ", ".join(i["name"] for i in high_issues)
        summary_parts.append(
            f"**High-severity issues requiring immediate attention:** {names}. "
            "These findings are based on the uploaded dataset and should be validated "
            "with additional surveys and contextual data before policy decisions are made."
        )
    elif med_issues:
        names = ", ".join(i["name"] for i in med_issues)
        summary_parts.append(
            f"**Moderate issues to monitor:** {names}."
        )
    else:
        summary_parts.append(
            "No high-severity issues were detected based on the available variables. "
            "Continue collecting granular data to deepen the analysis."
        )

    summary_parts.append(
        "*All findings are observational and derived from the uploaded dataset. "
        "Correlations observed here do not establish causal relationships. "
        "Targeted field research and expert analysis are recommended before drawing policy conclusions.*"
    )

    return "\n\n".join(summary_parts)


# ---------------------------------------------------------------------------
# Master story generator
# ---------------------------------------------------------------------------

def generate_story(df: pd.DataFrame, issues: list[dict]) -> dict[str, str]:
    """
    Generate a full demographic data story from the dataset.
    Returns a dict with keys: population, economic, education, employment,
    problems, affected, solutions, conclusion.
    """
    return {
        "population":  _section_population(df),
        "economic":    _section_economic(df),
        "education":   _section_education(df),
        "employment":  _section_employment(df),
        "problems":    _section_problems(issues),
        "affected":    _section_affected(df, issues),
        "solutions":   _section_solutions(issues),
        "conclusion":  _section_conclusion(df, issues),
    }


# ---------------------------------------------------------------------------
# AI-style insights
# ---------------------------------------------------------------------------

def generate_insights(df: pd.DataFrame, full_stats: dict) -> list[dict]:
    """
    Generate a list of insight dicts, each with:
      title, finding, evidence, affected_group, recommendation
    """
    insights = []
    total = len(df)

    # 1. Highest earning age group (mean)
    ag_inc = full_stats.get("income_by_age_group", pd.DataFrame())
    if not ag_inc.empty:
        top = ag_inc.sort_values("Mean Income", ascending=False).iloc[0]
        bot = ag_inc.sort_values("Mean Income", ascending=False).iloc[-1]
        insights.append({
            "title": "Highest Earning Age Group (Average)",
            "finding": f"The **{top['Group']}** age group earns the highest average income.",
            "evidence": (
                f"Mean income = {top['Mean Income']:,.0f} | "
                f"Median income = {top['Median Income']:,.0f} | "
                f"Sample size = {top['Count']:,}"
            ),
            "affected_group": top["Group"],
            "recommendation": (
                f"Examine what drives higher earnings in the {top['Group']} group "
                "(occupation, education, experience) and assess whether similar "
                "pathways can be expanded to other groups."
            ),
        })
        insights.append({
            "title": "Lowest Earning Age Group (Average)",
            "finding": f"The **{bot['Group']}** age group has the lowest average income.",
            "evidence": (
                f"Mean income = {bot['Mean Income']:,.0f} | "
                f"Median income = {bot['Median Income']:,.0f} | "
                f"Sample size = {bot['Count']:,}"
            ),
            "affected_group": bot["Group"],
            "recommendation": (
                f"Investigate factors contributing to lower earnings in the {bot['Group']} group. "
                "Consider targeted employment programmes, skills training, or financial support."
            ),
        })

    # 2. Highest earning age group (median)
    if not ag_inc.empty:
        top_m = ag_inc.sort_values("Median Income", ascending=False).iloc[0]
        insights.append({
            "title": "Highest Earning Age Group (Median)",
            "finding": f"The **{top_m['Group']}** age group has the highest median income.",
            "evidence": f"Median income = {top_m['Median Income']:,.0f}",
            "affected_group": top_m["Group"],
            "recommendation": "Use median income (not mean) as the primary benchmark to avoid distortion by extreme earners.",
        })

    # 3. Gender income gap
    gd_inc = full_stats.get("income_by_gender", pd.DataFrame())
    if not gd_inc.empty and len(gd_inc) >= 2:
        sorted_gd = gd_inc.sort_values("Median Income", ascending=False)
        top_g = sorted_gd.iloc[0]
        bot_g = sorted_gd.iloc[-1]
        gap_pct = round(100 * (top_g["Median Income"] - bot_g["Median Income"]) / max(top_g["Median Income"], 1), 1)
        insights.append({
            "title": "Gender Income Comparison",
            "finding": (
                f"**{top_g['Group']}** earns a higher median income than **{bot_g['Group']}** "
                f"by approximately {gap_pct}%."
            ),
            "evidence": (
                f"{top_g['Group']} median = {top_g['Median Income']:,.0f} | "
                f"{bot_g['Group']} median = {bot_g['Median Income']:,.0f}"
            ),
            "affected_group": bot_g["Group"],
            "recommendation": "Investigate pay equity and address structural barriers contributing to income differences.",
        })

    # 4. Education–income relationship
    edu_inc = full_stats.get("income_by_education", pd.DataFrame())
    if not edu_inc.empty and len(edu_inc) >= 2:
        top_e = edu_inc.iloc[0]
        bot_e = edu_inc.iloc[-1]
        insights.append({
            "title": "Education Level with Highest Income",
            "finding": f"**{top_e['Group']}** is associated with the highest median income in this dataset.",
            "evidence": (
                f"Median income = {top_e['Median Income']:,.0f} | "
                f"Mean income = {top_e['Mean Income']:,.0f} | "
                f"Sample size = {top_e['Count']:,}"
            ),
            "affected_group": top_e["Group"],
            "recommendation": (
                f"Expand access to {top_e['Group']}-level education as a long-term "
                "strategy to improve earning capacity across the population."
            ),
        })
        insights.append({
            "title": "Education Level with Lowest Income",
            "finding": f"**{bot_e['Group']}** is associated with the lowest median income.",
            "evidence": f"Median income = {bot_e['Median Income']:,.0f}",
            "affected_group": bot_e["Group"],
            "recommendation": "Prioritise educational upliftment and skills development for this group.",
        })

    # 5. Employment rate by age group
    emp_analysis = full_stats.get("employment_analysis", {})
    emp_by_age = emp_analysis.get("employment_by_age_group", pd.DataFrame())
    if isinstance(emp_by_age, pd.DataFrame) and not emp_by_age.empty:
        if "Unemployment Rate %" in emp_by_age.columns:
            highest_unemp = emp_by_age.dropna(subset=["Unemployment Rate %"]).sort_values("Unemployment Rate %", ascending=False).iloc[0]
            insights.append({
                "title": "Age Group with Highest Unemployment",
                "finding": f"The **{highest_unemp['Age Group']}** age group has the highest unemployment rate.",
                "evidence": f"Unemployment rate = {highest_unemp['Unemployment Rate %']}% | Count = {int(highest_unemp['Count']):,}",
                "affected_group": highest_unemp["Age Group"],
                "recommendation": (
                    f"Develop targeted employment support, skills training, and job placement "
                    f"services for the {highest_unemp['Age Group']} age group."
                ),
            })

    # 6. Gender employment rate
    gender_analysis = full_stats.get("gender_analysis", {})
    emp_by_gender = gender_analysis.get("employment_rate_by_gender", pd.Series(dtype=float))
    if isinstance(emp_by_gender, pd.Series) and len(emp_by_gender) >= 2:
        top_emp_g = emp_by_gender.idxmax()
        bot_emp_g = emp_by_gender.idxmin()
        insights.append({
            "title": "Gender with Highest Employment Rate",
            "finding": f"**{top_emp_g}** has the highest employment rate at {emp_by_gender[top_emp_g]}%.",
            "evidence": " | ".join([f"{g}: {r}%" for g, r in emp_by_gender.items()]),
            "affected_group": bot_emp_g,
            "recommendation": f"Address employment barriers facing the {bot_emp_g} population.",
        })

    # 7. Income group with most people
    income_freq = full_stats.get("income_freq_df", pd.DataFrame())
    if not income_freq.empty:
        top_bin = income_freq.sort_values("Count", ascending=False).iloc[0]
        insights.append({
            "title": "Most Common Income Range",
            "finding": f"The income range **{top_bin['Income Range']}** contains the most individuals.",
            "evidence": (
                f"Count = {top_bin['Count']:,} ({top_bin['Percentage (%)']:.1f}% of the dataset)"
            ),
            "affected_group": f"Earners in the {top_bin['Income Range']} range",
            "recommendation": "Policy interventions targeting this income band will have the broadest reach.",
        })

    # 8. Income descriptive summary
    inc_desc = full_stats.get("income_descriptive", {})
    if inc_desc and inc_desc.get("count", 0) > 0:
        mean_i = inc_desc.get("mean", 0)
        med_i  = inc_desc.get("median", 0)
        if mean_i and med_i and mean_i > 1.4 * med_i:
            insights.append({
                "title": "Income Distribution Skewness",
                "finding": "The income distribution is **right-skewed** — a small number of high earners inflate the mean.",
                "evidence": (
                    f"Mean = {mean_i:,.0f} | Median = {med_i:,.0f} | "
                    f"Skewness = {inc_desc.get('skewness', '—')}"
                ),
                "affected_group": "Majority of the population (below the mean)",
                "recommendation": (
                    "Use median income as the standard benchmark for policy planning. "
                    "Investigate the sources of extreme high incomes."
                ),
            })

    return insights
