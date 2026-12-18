"""
problem_identifier.py
---------------------
Identifies social and economic issues from the demographic dataset.
All findings are derived purely from the uploaded data — no hardcoded conclusions.

Each identified issue is returned as a dict with:
  name, evidence, affected_count, affected_pct, most_affected_group,
  explanation, suggested_solutions, severity  ('high'|'medium'|'low')
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.data_processor import (
    COL_AGE, COL_GENDER, COL_INCOME, COL_EDUCATION,
    COL_EMPLOYMENT, COL_REGION, COL_AGE_GROUP, AGE_LABELS,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

EMPLOYED_LABELS = {
    "employed", "full-time", "part-time", "self-employed",
    "full time", "part time",
}
LOW_EDU_LABELS = {
    "no formal education", "primary school", "some primary",
    "no education", "none",
}
BASIC_EDU_LABELS = LOW_EDU_LABELS | {"secondary school", "some secondary"}


def _employed_mask(df: pd.DataFrame) -> pd.Series:
    if COL_EMPLOYMENT not in df.columns:
        return pd.Series(False, index=df.index)
    return df[COL_EMPLOYMENT].str.lower().str.strip().isin(EMPLOYED_LABELS)


def _unemployed_mask(df: pd.DataFrame) -> pd.Series:
    if COL_EMPLOYMENT not in df.columns:
        return pd.Series(False, index=df.index)
    return df[COL_EMPLOYMENT].str.lower().str.strip() == "unemployed"


def _pct(n: int, total: int) -> float:
    return round(100 * n / max(total, 1), 1)


# ---------------------------------------------------------------------------
# Individual issue detectors
# ---------------------------------------------------------------------------

def _check_low_education(df: pd.DataFrame, total: int) -> dict | None:
    if COL_EDUCATION not in df.columns:
        return None
    low_edu_mask = df[COL_EDUCATION].str.lower().str.strip().isin(LOW_EDU_LABELS)
    basic_edu_mask = df[COL_EDUCATION].str.lower().str.strip().isin(BASIC_EDU_LABELS)
    n_low   = int(low_edu_mask.sum())
    n_basic = int(basic_edu_mask.sum())
    pct_low  = _pct(n_low, total)
    pct_basic = _pct(n_basic, total)

    if pct_low < 5:
        return None  # Not a significant issue

    # Most affected age group
    if COL_AGE_GROUP in df.columns:
        age_edu = df[low_edu_mask][COL_AGE_GROUP].value_counts()
        most_affected = age_edu.idxmax() if not age_edu.empty else "Unknown"
    else:
        most_affected = "Unknown"

    severity = "high" if pct_low > 20 else "medium" if pct_low > 10 else "low"

    return {
        "name": "Low Educational Attainment",
        "evidence": (
            f"{n_low:,} people ({pct_low}% of the dataset) have no formal education "
            f"or only primary schooling. Including secondary-level education, "
            f"{n_basic:,} people ({pct_basic}%) have basic or below-basic educational attainment."
        ),
        "affected_count": n_low,
        "affected_pct": pct_low,
        "most_affected_group": f"Age group: {most_affected}",
        "explanation": (
            "Lower educational attainment is associated with reduced access to "
            "skilled employment, lower earning potential, and increased vulnerability "
            "to economic shocks. Note: correlation does not establish direct causation."
        ),
        "suggested_solutions": [
            "Expand access to affordable and free public education.",
            "Introduce adult literacy and continuing education programmes.",
            "Provide vocational training and skill development courses.",
            "Offer need-based scholarships and financial support.",
            "Run community-level career guidance and awareness campaigns.",
        ],
        "severity": severity,
    }


def _check_unemployment(df: pd.DataFrame, total: int) -> dict | None:
    if COL_EMPLOYMENT not in df.columns:
        return None

    unemp_mask = _unemployed_mask(df)
    n_unemp = int(unemp_mask.sum())
    pct_unemp = _pct(n_unemp, total)

    if pct_unemp < 5:
        return None

    # Most affected groups
    affected_details = []
    if COL_AGE_GROUP in df.columns:
        by_age = df[unemp_mask][COL_AGE_GROUP].value_counts()
        pct_by_age = (by_age / df[COL_AGE_GROUP].value_counts() * 100).dropna().round(1)
        most_unemp_age = pct_by_age.idxmax() if not pct_by_age.empty else "Unknown"
        affected_details.append(f"age group {most_unemp_age}")

    if COL_GENDER in df.columns:
        by_gender = df[unemp_mask][COL_GENDER].value_counts()
        pct_by_gender = (by_gender / df[COL_GENDER].value_counts() * 100).dropna().round(1)
        most_unemp_gender = pct_by_gender.idxmax() if not pct_by_gender.empty else "Unknown"
        affected_details.append(f"{most_unemp_gender}")

    most_affected = " and ".join(affected_details) if affected_details else "Unknown"
    severity = "high" if pct_unemp > 20 else "medium" if pct_unemp > 10 else "low"

    return {
        "name": "Unemployment",
        "evidence": (
            f"{n_unemp:,} people ({pct_unemp}% of the dataset) are recorded as unemployed."
        ),
        "affected_count": n_unemp,
        "affected_pct": pct_unemp,
        "most_affected_group": most_affected,
        "explanation": (
            "Unemployment may result from multiple structural and individual factors "
            "including skill mismatches, lack of job opportunities, educational gaps, "
            "or economic downturns. The dataset does not contain explicit unemployment "
            "reasons, so specific causes cannot be determined from this data alone."
        ),
        "suggested_solutions": [
            "Invest in vocational training and reskilling programmes.",
            "Create job placement services and employment exchanges.",
            "Support small business development and entrepreneurship.",
            "Address barriers to employment for most affected demographic groups.",
            "Collect unemployment reason data for more targeted interventions.",
        ],
        "severity": severity,
    }


def _check_low_income(df: pd.DataFrame, total: int) -> dict | None:
    if COL_INCOME not in df.columns:
        return None

    inc = df[COL_INCOME].dropna()
    if inc.empty:
        return None

    # Define low income as bottom 25th percentile
    p25 = float(inc.quantile(0.25))
    median = float(inc.median())
    low_inc_mask = df[COL_INCOME] < p25
    n_low = int(low_inc_mask.sum())
    pct_low = _pct(n_low, total)

    # Most affected
    most_affected_parts = []
    if COL_AGE_GROUP in df.columns:
        by_age = df[low_inc_mask][COL_AGE_GROUP].value_counts()
        if not by_age.empty:
            most_affected_parts.append(f"age group {by_age.idxmax()}")
    if COL_EDUCATION in df.columns:
        by_edu = df[low_inc_mask][COL_EDUCATION].value_counts()
        if not by_edu.empty:
            most_affected_parts.append(f"education level '{by_edu.idxmax()}'")

    most_affected = "; ".join(most_affected_parts) if most_affected_parts else "Bottom income quartile"
    severity = "high" if pct_low > 30 else "medium"

    return {
        "name": "Low Income Population",
        "evidence": (
            f"{n_low:,} people ({pct_low}% of the dataset) earn below the 25th percentile "
            f"income threshold of {p25:,.0f}. The overall median income is {median:,.0f}."
        ),
        "affected_count": n_low,
        "affected_pct": pct_low,
        "most_affected_group": most_affected,
        "explanation": (
            "A substantial portion of the population earns in the lower income bracket. "
            "Low income is associated with limited access to healthcare, education, and "
            "basic services. The correlation with education level and employment status "
            "observed in this dataset warrants attention."
        ),
        "suggested_solutions": [
            "Introduce or strengthen minimum wage regulations.",
            "Provide targeted financial assistance and social safety nets.",
            "Expand access to affordable healthcare and housing.",
            "Create pathways to higher-skilled employment through training.",
            "Investigate root causes through dedicated household surveys.",
        ],
        "severity": severity,
    }


def _check_income_inequality(df: pd.DataFrame, total: int) -> dict | None:
    if COL_INCOME not in df.columns:
        return None

    inc = df[COL_INCOME].dropna()
    if inc.empty or len(inc) < 10:
        return None

    mean_inc   = float(inc.mean())
    median_inc = float(inc.median())

    # Gini coefficient approximation
    sorted_inc = np.sort(inc.values)
    n = len(sorted_inc)
    cumsum = np.cumsum(sorted_inc)
    gini = (n + 1 - 2 * np.sum(cumsum) / (cumsum[-1] * n)) / n if cumsum[-1] > 0 else 0
    gini = round(float(gini), 3)

    # Top-10% share
    p90 = float(inc.quantile(0.90))
    top10_pct = round(100 * inc[inc >= p90].sum() / max(inc.sum(), 1), 1)

    # Only flag if skew is significant
    if mean_inc <= 1.3 * median_inc and gini < 0.35:
        return None

    severity = "high" if gini > 0.5 or mean_inc > 1.8 * median_inc else "medium"

    return {
        "name": "Income Inequality",
        "evidence": (
            f"The mean income ({mean_inc:,.0f}) is {round(mean_inc/max(median_inc,1),2)}x "
            f"the median income ({median_inc:,.0f}), indicating a right-skewed distribution. "
            f"The estimated Gini coefficient is {gini} and the top 10% earners hold "
            f"{top10_pct}% of total income in this dataset."
        ),
        "affected_count": total,
        "affected_pct": 100.0,
        "most_affected_group": "Lower income groups (bottom 50%)",
        "explanation": (
            "A large gap between mean and median income suggests that high earners are "
            "pulling the average upward. This can mask the economic reality for the "
            "majority of the population. Income inequality is associated with reduced "
            "social mobility and increased poverty risk."
        ),
        "suggested_solutions": [
            "Review progressive taxation and redistribution policies.",
            "Invest in education and skills to broaden earning potential.",
            "Strengthen social welfare programmes for low-income groups.",
            "Encourage wage transparency to reduce pay gaps.",
            "Conduct more granular surveys on income sources and wealth.",
        ],
        "severity": severity,
    }


def _check_gender_income_gap(df: pd.DataFrame, total: int) -> dict | None:
    if COL_GENDER not in df.columns or COL_INCOME not in df.columns:
        return None

    gdf = df.dropna(subset=[COL_GENDER, COL_INCOME])
    if gdf.empty:
        return None

    gender_medians = gdf.groupby(COL_GENDER)[COL_INCOME].median()
    gender_means   = gdf.groupby(COL_GENDER)[COL_INCOME].mean()

    if "Male" not in gender_medians.index or "Female" not in gender_medians.index:
        return None

    male_median   = float(gender_medians["Male"])
    female_median = float(gender_medians["Female"])
    male_mean     = float(gender_means["Male"])
    female_mean   = float(gender_means["Female"])

    gap_pct = round(100 * (male_median - female_median) / max(male_median, 1), 1)
    if abs(gap_pct) < 5:
        return None

    higher_gender = "Male" if male_median > female_median else "Female"
    lower_gender  = "Female" if higher_gender == "Male" else "Male"
    severity = "high" if abs(gap_pct) > 20 else "medium"

    return {
        "name": "Gender-Based Income Disparity",
        "evidence": (
            f"Median income: Male = {male_median:,.0f}, Female = {female_median:,.0f}. "
            f"Mean income: Male = {male_mean:,.0f}, Female = {female_mean:,.0f}. "
            f"{higher_gender} earners have a median income approximately {abs(gap_pct)}% "
            f"higher than {lower_gender} earners in this dataset."
        ),
        "affected_count": int((gdf[COL_GENDER] == lower_gender).sum()),
        "affected_pct": _pct(int((gdf[COL_GENDER] == lower_gender).sum()), total),
        "most_affected_group": f"{lower_gender} population",
        "explanation": (
            "A measurable income gap exists between male and female respondents in this dataset. "
            "This may reflect occupational segregation, differences in working hours, "
            "career interruptions, or structural discrimination. The dataset does not "
            "contain enough variables to isolate the precise cause."
        ),
        "suggested_solutions": [
            "Implement and enforce equal pay for equal work legislation.",
            "Promote gender-diverse hiring and leadership representation.",
            "Provide affordable childcare to reduce career disruption.",
            "Conduct pay equity audits in organisations.",
            "Support flexible work arrangements to reduce gender career gaps.",
        ],
        "severity": severity,
    }


def _check_education_employment_link(df: pd.DataFrame, total: int) -> dict | None:
    """Check if lower-educated groups have significantly lower employment rates."""
    if COL_EDUCATION not in df.columns or COL_EMPLOYMENT not in df.columns:
        return None

    df2 = df.copy()
    df2["_employed"] = _employed_mask(df2)

    emp_by_edu = df2.groupby(COL_EDUCATION)["_employed"].mean().mul(100).round(1)
    if emp_by_edu.empty or len(emp_by_edu) < 2:
        return None

    low_edu_subset = {k: v for k, v in emp_by_edu.items()
                      if str(k).lower() in LOW_EDU_LABELS | BASIC_EDU_LABELS}
    high_edu_subset = {k: v for k, v in emp_by_edu.items()
                       if str(k).lower() not in BASIC_EDU_LABELS}

    if not low_edu_subset or not high_edu_subset:
        return None

    avg_low_emp  = round(np.mean(list(low_edu_subset.values())), 1)
    avg_high_emp = round(np.mean(list(high_edu_subset.values())), 1)
    gap = avg_high_emp - avg_low_emp

    if gap < 10:
        return None

    n_low_edu = int(df[COL_EDUCATION].str.lower().str.strip().isin(
        LOW_EDU_LABELS | BASIC_EDU_LABELS).sum())

    severity = "high" if gap > 25 else "medium"

    return {
        "name": "Education–Employment Gap",
        "evidence": (
            f"People with lower educational attainment have an average employment rate of "
            f"{avg_low_emp}%, compared to {avg_high_emp}% for higher-educated groups — "
            f"a gap of {gap:.1f} percentage points."
        ),
        "affected_count": n_low_edu,
        "affected_pct": _pct(n_low_edu, total),
        "most_affected_group": "People with basic or below-basic education",
        "explanation": (
            "A positive correlation between education level and employment rate is observed "
            "in this dataset. While correlation does not prove causation, this pattern "
            "suggests that lower-educated groups may face greater barriers to employment."
        ),
        "suggested_solutions": [
            "Invest in vocational education aligned with labour market demand.",
            "Provide bridging programmes for low-educated job seekers.",
            "Develop employer incentives for hiring and training low-skilled workers.",
            "Expand free and subsidised technical training programmes.",
        ],
        "severity": severity,
    }


def _check_youth_unemployment(df: pd.DataFrame, total: int) -> dict | None:
    if COL_AGE_GROUP not in df.columns or COL_EMPLOYMENT not in df.columns:
        return None

    youth_ages = ["18-24", "25-34"]
    youth_df = df[df[COL_AGE_GROUP].isin(youth_ages)]
    if len(youth_df) < 10:
        return None

    unemp_rate = round(100 * _unemployed_mask(youth_df).sum() / max(len(youth_df), 1), 1)
    overall_unemp = round(100 * _unemployed_mask(df).sum() / max(total, 1), 1)

    if unemp_rate < 10 or unemp_rate <= overall_unemp * 1.2:
        return None

    n_youth_unemp = int(_unemployed_mask(youth_df).sum())
    severity = "high" if unemp_rate > 25 else "medium"

    return {
        "name": "Youth Unemployment",
        "evidence": (
            f"{n_youth_unemp:,} young people (aged 18–34) are unemployed in this dataset, "
            f"representing a youth unemployment rate of {unemp_rate}% — "
            f"compared to the overall rate of {overall_unemp}%."
        ),
        "affected_count": n_youth_unemp,
        "affected_pct": _pct(n_youth_unemp, total),
        "most_affected_group": "Youth (aged 18–34)",
        "explanation": (
            "Youth unemployment is elevated compared to the overall population in this "
            "dataset. Young people entering the labour market may face skill mismatches, "
            "experience requirements, or limited entry-level opportunities."
        ),
        "suggested_solutions": [
            "Introduce structured internship and apprenticeship programmes.",
            "Align education curricula with current labour market needs.",
            "Create youth entrepreneurship support and micro-finance schemes.",
            "Establish career mentorship and job placement services for youth.",
            "Consider dedicated youth employment policies and targeted incentives.",
        ],
        "severity": severity,
    }


def _check_elderly_income(df: pd.DataFrame, total: int) -> dict | None:
    if COL_AGE_GROUP not in df.columns or COL_INCOME not in df.columns:
        return None

    elderly_df = df[df[COL_AGE_GROUP] == "65+"]
    if len(elderly_df) < 10:
        return None

    inc_elderly = elderly_df[COL_INCOME].dropna()
    inc_all     = df[COL_INCOME].dropna()
    if inc_elderly.empty or inc_all.empty:
        return None

    median_elderly = float(inc_elderly.median())
    median_all     = float(inc_all.median())

    if median_elderly >= 0.75 * median_all:
        return None

    gap_pct = round(100 * (median_all - median_elderly) / max(median_all, 1), 1)
    n_elderly = len(elderly_df)
    severity = "high" if gap_pct > 40 else "medium"

    return {
        "name": "Low Income Among Elderly Population",
        "evidence": (
            f"The 65+ age group has a median income of {median_elderly:,.0f}, "
            f"which is {gap_pct}% below the overall dataset median of {median_all:,.0f}. "
            f"There are {n_elderly:,} elderly individuals in the dataset."
        ),
        "affected_count": n_elderly,
        "affected_pct": _pct(n_elderly, total),
        "most_affected_group": "Elderly population (65+)",
        "explanation": (
            "The elderly population in this dataset has significantly lower income. "
            "This may reflect retirement, reduced working capacity, or inadequate "
            "pension provision. Without detailed retirement income data, specific "
            "conclusions cannot be drawn."
        ),
        "suggested_solutions": [
            "Strengthen pension and retirement benefit systems.",
            "Develop elderly-focused social protection programmes.",
            "Provide subsidised healthcare access for older populations.",
            "Support flexible employment opportunities for willing elderly workers.",
        ],
        "severity": severity,
    }


# ---------------------------------------------------------------------------
# Master function
# ---------------------------------------------------------------------------

def identify_problems(df: pd.DataFrame) -> list[dict]:
    """
    Run all issue detectors and return a list of identified problem dicts.
    Only returns issues with actual statistical evidence from the data.
    Issues are sorted by severity (high → medium → low).
    """
    total = len(df)
    if total == 0:
        return []

    detectors = [
        _check_low_education,
        _check_unemployment,
        _check_low_income,
        _check_income_inequality,
        _check_gender_income_gap,
        _check_education_employment_link,
        _check_youth_unemployment,
        _check_elderly_income,
    ]

    issues = []
    for detector in detectors:
        try:
            result = detector(df, total)
            if result is not None:
                issues.append(result)
        except Exception:
            pass  # Silently skip if a detector fails on unusual data

    severity_order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda x: severity_order.get(x.get("severity", "low"), 2))

    return issues
