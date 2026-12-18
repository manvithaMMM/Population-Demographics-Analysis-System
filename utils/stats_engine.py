"""
stats_engine.py
---------------
Comprehensive statistical analysis engine for the Population Demographics
Analysis System.

Provides:
  - Descriptive statistics (mean, median, mode, std, variance, min, max,
    range, quartiles, percentages, frequency distributions)
  - Cross-group comparisons (income by age group, gender, education,
    employment)
  - Age group analysis
  - Gender analysis
  - Education analysis
  - Employment analysis
  - Income distribution binning
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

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


def _safe_mode(series: pd.Series):
    """Return the first mode for a series, or None if empty."""
    if series.empty:
        return None
    m = series.mode()
    return m.iloc[0] if not m.empty else None


def _positive_income_mode(series: pd.Series):
    """Calculate mode from positive income values only."""
    positive = pd.to_numeric(series, errors="coerce").dropna()
    positive = positive[positive > 0]
    return _safe_mode(positive)


def _format_pvalue(p_value):
    if p_value is None:
        return None
    if p_value < 0.001:
        return "<0.001"
    return f"{p_value:.4f}"


def _employed_mask(df: pd.DataFrame) -> pd.Series:
    """Boolean mask: True where the person is employed."""
    if COL_EMPLOYMENT not in df.columns:
        return pd.Series(False, index=df.index)
    return df[COL_EMPLOYMENT].str.lower().str.strip().isin(EMPLOYED_LABELS)


def _unemployed_mask(df: pd.DataFrame) -> pd.Series:
    """Boolean mask: True where the person is unemployed."""
    if COL_EMPLOYMENT not in df.columns:
        return pd.Series(False, index=df.index)
    return df[COL_EMPLOYMENT].str.lower().str.strip() == "unemployed"


# ---------------------------------------------------------------------------
# 1. Full descriptive statistics for a numeric series
# ---------------------------------------------------------------------------

def descriptive_stats(series: pd.Series, label: str = "Variable") -> dict:
    """
    Return a comprehensive dict of descriptive statistics for a numeric Series.
    Keys: label, count, mean, median, mode, std, variance, min, max, range,
          q1, q3, iqr, p10, p90, skewness, kurtosis
    """
    s = series.dropna()
    if s.empty:
        return {"label": label, "count": 0}

    q1   = float(s.quantile(0.25))
    q3   = float(s.quantile(0.75))
    p10  = float(s.quantile(0.10))
    p90  = float(s.quantile(0.90))
    mode_val = _positive_income_mode(s) if label.lower() == "income" else _safe_mode(s)

    return {
        "label":    label,
        "count":    int(s.count()),
        "mean":     round(float(s.mean()), 2),
        "median":   round(float(s.median()), 2),
        "mode":     round(float(mode_val), 2) if mode_val is not None else None,
        "std":      round(float(s.std()), 2),
        "variance": round(float(s.var()), 2),
        "min":      round(float(s.min()), 2),
        "max":      round(float(s.max()), 2),
        "range":    round(float(s.max() - s.min()), 2),
        "q1":       round(q1, 2),
        "q3":       round(q3, 2),
        "iqr":      round(q3 - q1, 2),
        "p10":      round(p10, 2),
        "p90":      round(p90, 2),
        "skewness": round(float(scipy_stats.skew(s)), 3),
        "kurtosis": round(float(scipy_stats.kurtosis(s)), 3),
    }


# ---------------------------------------------------------------------------
# 2. Income distribution bins
# ---------------------------------------------------------------------------

def compute_income_bins(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """
    Create income frequency distribution using data-driven bin boundaries.
    Returns (frequency_df, bin_edges).
    """
    if COL_INCOME not in df.columns:
        return pd.DataFrame(), []

    inc = df[COL_INCOME].dropna()
    if inc.empty:
        return pd.DataFrame(), []

    inc_min = float(inc.min())
    inc_max = float(inc.max())

    # Build round bin edges
    span = inc_max - inc_min
    if span <= 0:
        return pd.DataFrame(), []

    # Choose about 8–12 bins with round numbers
    raw_step = span / 10
    magnitude = 10 ** int(np.floor(np.log10(raw_step))) if raw_step > 0 else 1
    step = round(raw_step / magnitude) * magnitude
    step = max(step, 1)

    start = int(np.floor(inc_min / step) * step)
    edges = []
    v = start
    while v <= inc_max + step:
        edges.append(v)
        v += step
    if len(edges) < 2:
        edges = [inc_min, inc_max]

    labels = []
    for i in range(len(edges) - 1):
        lo = edges[i]
        hi = edges[i + 1]
        labels.append(f"{lo:,.0f} – {hi:,.0f}")

    counts, _ = np.histogram(inc, bins=edges)
    total = counts.sum()

    freq_df = pd.DataFrame({
        "Income Range":    labels,
        "Count":           counts,
        "Percentage (%)":  (counts / max(total, 1) * 100).round(1),
    })

    return freq_df, edges


# ---------------------------------------------------------------------------
# 3. Income analysis by demographic group
# ---------------------------------------------------------------------------

def income_stats_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Calculate income statistics grouped by a categorical column.
    Returns DataFrame with columns:
      Group, Count, Mean Income, Median Income, Mode Income,
      Std Dev, Min Income, Max Income, Q1, Q3
    """
    if group_col not in df.columns or COL_INCOME not in df.columns:
        return pd.DataFrame()

    subset = df.dropna(subset=[group_col, COL_INCOME])
    if subset.empty:
        return pd.DataFrame()

    rows = []
    for grp, grp_df in subset.groupby(group_col):
        inc = grp_df[COL_INCOME]
        mode_val = _positive_income_mode(inc)
        rows.append({
            "Group":        grp,
            "Count":        len(inc),
            "Mean Income":  round(float(inc.mean()), 2),
            "Median Income": round(float(inc.median()), 2),
            "Mode Income":  round(float(mode_val), 2) if mode_val is not None else None,
            "Std Dev":      round(float(inc.std()), 2),
            "Min Income":   round(float(inc.min()), 2),
            "Max Income":   round(float(inc.max()), 2),
            "Q1":           round(float(inc.quantile(0.25)), 2),
            "Q3":           round(float(inc.quantile(0.75)), 2),
        })

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values("Median Income", ascending=False).reset_index(drop=True)
    return result


# ---------------------------------------------------------------------------
# 4. Age group comprehensive analysis
# ---------------------------------------------------------------------------

def age_group_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each age group calculate:
    Count, Avg Age, Mean Income, Median Income, Mode Income,
    Employment Rate (%), Unemployment Rate (%), most common Education.
    """
    if COL_AGE_GROUP not in df.columns:
        return pd.DataFrame()

    rows = []
    for grp in AGE_LABELS:
        sub = df[df[COL_AGE_GROUP] == grp]
        if sub.empty:
            continue

        n = len(sub)

        # Income
        inc = sub[COL_INCOME].dropna() if COL_INCOME in sub.columns else pd.Series(dtype=float)
        mean_inc   = round(float(inc.mean()), 2)   if not inc.empty else None
        median_inc = round(float(inc.median()), 2) if not inc.empty else None
        positive_mode = _positive_income_mode(inc)
        mode_inc = round(float(positive_mode), 2) if positive_mode is not None else None

        # Employment
        emp_rate  = round(100 * _employed_mask(sub).sum() / n, 1) if n > 0 else None
        unemp_rate = round(100 * _unemployed_mask(sub).sum() / n, 1) if n > 0 else None

        # Education
        top_edu = None
        if COL_EDUCATION in sub.columns:
            edu_counts = sub[COL_EDUCATION].dropna().value_counts()
            top_edu = edu_counts.idxmax() if not edu_counts.empty else None

        rows.append({
            "Age Group":          grp,
            "Count":              n,
            "Mean Income":        mean_inc,
            "Median Income":      median_inc,
            "Mode Income":        mode_inc,
            "Employment Rate %":  emp_rate,
            "Unemployment Rate %": unemp_rate,
            "Top Education":      top_edu,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Gender statistical analysis
# ---------------------------------------------------------------------------

def gender_analysis(df: pd.DataFrame) -> dict:
    """
    Returns a dict with:
      - distribution: Series of counts by gender
      - income_by_gender: DataFrame from income_stats_by_group
      - employment_rate_by_gender: Series
      - education_by_gender: crosstab DataFrame
    """
    result = {}

    if COL_GENDER not in df.columns:
        return result

    result["distribution"] = df[COL_GENDER].value_counts()

    # Income by gender
    result["income_by_gender"] = income_stats_by_group(df, COL_GENDER)

    # Employment rate by gender
    if COL_EMPLOYMENT in df.columns:
        emp_df = df.copy()
        emp_df["_employed"] = _employed_mask(emp_df)
        emp_rate = (
            emp_df.groupby(COL_GENDER)["_employed"]
            .mean()
            .mul(100)
            .round(1)
        )
        result["employment_rate_by_gender"] = emp_rate

    # Education distribution by gender
    if COL_EDUCATION in df.columns:
        result["education_by_gender"] = pd.crosstab(df[COL_GENDER], df[COL_EDUCATION])

    return result


# ---------------------------------------------------------------------------
# 6. Education statistical analysis
# ---------------------------------------------------------------------------

def education_analysis(df: pd.DataFrame) -> dict:
    """
    Returns:
      - distribution: Series
      - income_by_education: DataFrame
      - employment_rate_by_education: Series
      - age_by_education: mean age per education level
    """
    result = {}

    if COL_EDUCATION not in df.columns:
        return result

    result["distribution"] = df[COL_EDUCATION].value_counts()

    # Income by education
    result["income_by_education"] = income_stats_by_group(df, COL_EDUCATION)

    # Employment rate
    if COL_EMPLOYMENT in df.columns:
        emp_df = df.copy()
        emp_df["_employed"] = _employed_mask(emp_df)
        result["employment_rate_by_education"] = (
            emp_df.groupby(COL_EDUCATION)["_employed"]
            .mean()
            .mul(100)
            .round(1)
        )

    # Mean age by education
    if COL_AGE in df.columns:
        result["age_by_education"] = df.groupby(COL_EDUCATION)[COL_AGE].mean().round(1)

    return result


# ---------------------------------------------------------------------------
# 7. Employment statistical analysis
# ---------------------------------------------------------------------------

def employment_analysis(df: pd.DataFrame) -> dict:
    """
    Returns:
      - distribution: Series of employment status counts
      - employed_count / unemployed_count / employment_pct / unemployment_pct
      - income_by_employment: DataFrame
      - employment_by_age_group: DataFrame
      - employment_by_gender: crosstab
      - employment_by_education: crosstab
      - has_unemployment_reason: bool
      - unemployment_reasons: Series (if column exists)
    """
    result = {}

    if COL_EMPLOYMENT not in df.columns:
        return result

    dist = df[COL_EMPLOYMENT].value_counts()
    result["distribution"] = dist

    total = len(df)
    emp_mask  = _employed_mask(df)
    unemp_mask = _unemployed_mask(df)

    result["employed_count"]   = int(emp_mask.sum())
    result["unemployed_count"] = int(unemp_mask.sum())
    result["employment_pct"]   = round(100 * emp_mask.sum() / max(total, 1), 1)
    result["unemployment_pct"] = round(100 * unemp_mask.sum() / max(total, 1), 1)

    # Income by employment
    result["income_by_employment"] = income_stats_by_group(df, COL_EMPLOYMENT)

    # By age group
    if COL_AGE_GROUP in df.columns:
        emp_df = df.copy()
        emp_df["_employed"] = emp_mask
        emp_df["_unemployed"] = unemp_mask
        by_age = emp_df.groupby(COL_AGE_GROUP).agg(
            Count=(COL_AGE_GROUP, "count"),
            Employment_Rate=("_employed", lambda x: round(100 * x.mean(), 1)),
            Unemployment_Rate=("_unemployed", lambda x: round(100 * x.mean(), 1)),
        ).reindex(AGE_LABELS).dropna(how="all").reset_index()
        by_age.columns = ["Age Group", "Count", "Employment Rate %", "Unemployment Rate %"]
        result["employment_by_age_group"] = by_age

    # By gender
    if COL_GENDER in df.columns:
        result["employment_by_gender"] = pd.crosstab(df[COL_GENDER], df[COL_EMPLOYMENT])

    # By education
    if COL_EDUCATION in df.columns:
        result["employment_by_education"] = pd.crosstab(df[COL_EDUCATION], df[COL_EMPLOYMENT])

    # Unemployment reason (optional column)
    unemp_reason_col = None
    exact_reason_names = {
        "unemployment reason", "reason for unemployment",
        "cause of unemployment", "employment reason", "job search status",
    }
    for col in df.columns:
        normalized = col.strip().lower()
        if normalized in exact_reason_names:
            unemp_reason_col = col
            break
    if unemp_reason_col is None:
        for col in df.columns:
            normalized = col.strip().lower()
            if "unemployment" in normalized and ("reason" in normalized or "cause" in normalized):
                unemp_reason_col = col
                break

    result["has_unemployment_reason"] = unemp_reason_col is not None
    if unemp_reason_col:
        unemp_subset = df[unemp_mask]
        result["unemployment_reasons"] = unemp_subset[unemp_reason_col].value_counts()
        result["unemployment_reason_col"] = unemp_reason_col

    return result


# ---------------------------------------------------------------------------
# 8. Full statistical summary (all in one)
# ---------------------------------------------------------------------------

def compute_full_stats(df: pd.DataFrame) -> dict:
    """
    Master function: computes and returns all statistical analyses.
    Returns a large dict keyed by analysis type.
    """
    out = {}

    # Descriptive stats for Age and Income
    if COL_AGE in df.columns:
        out["age_descriptive"] = descriptive_stats(df[COL_AGE], label="Age")
    if COL_INCOME in df.columns:
        out["income_descriptive"] = descriptive_stats(df[COL_INCOME], label="Income")

    # Income bins
    out["income_freq_df"], out["income_bin_edges"] = compute_income_bins(df)

    # Cross-group income
    for col, key in [
        (COL_AGE_GROUP,  "income_by_age_group"),
        (COL_GENDER,     "income_by_gender"),
        (COL_EDUCATION,  "income_by_education"),
        (COL_EMPLOYMENT, "income_by_employment"),
        (COL_REGION,     "income_by_region"),
    ]:
        out[key] = income_stats_by_group(df, col)

    # Detailed analyses
    out["age_group_table"]  = age_group_analysis(df)
    out["gender_analysis"]  = gender_analysis(df)
    out["education_analysis"] = education_analysis(df)
    out["employment_analysis"] = employment_analysis(df)

    return out


def compute_statistical_hypotheses(df: pd.DataFrame) -> list[dict]:
    """
    Generate data-derived hypothesis test results for available demographic variables.
    Small or sparse samples are reported as untestable rather than fabricated.
    """
    alpha = 0.05
    hypotheses = []

    def add(title, h0, h1, variables, method, result, p_value=None,
            conclusion="Cannot conclude", interpretation="",
            valid=True):
        hypotheses.append({
            "title": title,
            "h0": h0,
            "h1": h1,
            "variables": variables,
            "method": method,
            "result": result,
            "p_value": _format_pvalue(p_value),
            "alpha": alpha,
            "conclusion": conclusion if valid else "Test not valid",
            "interpretation": interpretation,
        })

    def missing(title, h0, h1, variables, reason):
        add(title, h0, h1, variables, "Not applicable",
            reason, valid=False,
            interpretation="No statistical test was performed because the required data are unavailable.")

    # Education and employment
    if COL_EDUCATION in df.columns and COL_EMPLOYMENT in df.columns:
        ct = pd.crosstab(df[COL_EDUCATION].dropna(), df[COL_EMPLOYMENT].dropna())
        if ct.size and ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi = scipy_stats.chi2_contingency(ct)
            valid = chi[0] > 0 and chi[3].size > 0 and bool(np.all(chi[3] >= 1)) and \
                    bool(np.mean(chi[3] >= 5) >= 0.80)
            if valid:
                conclusion = "Reject H0" if chi[1] < alpha else "Fail to Reject H0"
                add(
                    "Education and Employment",
                    "Education level and employment status are independent.",
                    "Education level is associated with employment status.",
                    f"{COL_EDUCATION}; {COL_EMPLOYMENT}",
                    "Chi-square test of association",
                    f"Chi-square statistic = {chi[0]:.3f}; "
                    f"observed table size = {ct.shape[0]} x {ct.shape[1]}",
                    chi[1], conclusion,
                    "The result indicates an association in this sample." if chi[1] < alpha
                    else "The result does not provide sufficient evidence of an association.",
                )
            else:
                add(
                    "Education and Employment",
                    "Education level and employment status are independent.",
                    "Education level is associated with employment status.",
                    f"{COL_EDUCATION}; {COL_EMPLOYMENT}",
                    "Chi-square test of association",
                    "Chi-square assumptions are not adequately met (expected counts are too small).",
                    valid=False,
                    interpretation="Use a larger sample or combine sparse categories before testing.",
                )
        else:
            missing("Education and Employment",
                    "Education level and employment status are independent.",
                    "Education level is associated with employment status.",
                    f"{COL_EDUCATION}; {COL_EMPLOYMENT}",
                    "The dataset needs at least two education categories and two employment statuses.")
    else:
        missing("Education and Employment",
                "Education level and employment status are independent.",
                "Education level is associated with employment status.",
                "Education; Employment",
                "One or both required columns are missing.")

    # Age groups and unemployment
    if COL_AGE_GROUP in df.columns and COL_EMPLOYMENT in df.columns:
        clean = df[[COL_AGE_GROUP, COL_EMPLOYMENT]].dropna()
        ct = pd.crosstab(clean[COL_AGE_GROUP], clean[COL_EMPLOYMENT])
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi = scipy_stats.chi2_contingency(ct)
            valid = bool(np.mean(chi[3] >= 5) >= 0.80) and bool(np.all(chi[3] >= 1))
            if valid:
                conclusion = "Reject H0" if chi[1] < alpha else "Fail to Reject H0"
                add("Age Group and Unemployment",
                    "Unemployment status is independent of age group.",
                    "Unemployment status differs across age groups.",
                    f"{COL_AGE_GROUP}; {COL_EMPLOYMENT}",
                    "Chi-square test of association",
                    f"Chi-square statistic = {chi[0]:.3f}; "
                    f"observed table size = {ct.shape[0]} x {ct.shape[1]}",
                    chi[1], conclusion,
                    "Observed unemployment status is associated with age group in the dataset."
                    if chi[1] < alpha
                    else "No statistically significant difference was detected across age groups.")
            else:
                add("Age Group and Unemployment",
                    "Unemployment status is independent of age group.",
                    "Unemployment status differs across age groups.",
                    f"{COL_AGE_GROUP}; {COL_EMPLOYMENT}",
                    "Chi-square test of association",
                    "Chi-square assumptions are not adequately met (expected counts are too small).",
                    valid=False,
                    interpretation="Use larger age-group samples or combine sparse groups.")
        else:
            missing("Age Group and Unemployment",
                    "Unemployment status is independent of age group.",
                    "Unemployment status differs across age groups.",
                    f"{COL_AGE_GROUP}; {COL_EMPLOYMENT}",
                    "At least two age groups and two employment statuses are required.")
    else:
        missing("Age Group and Unemployment",
                "Unemployment status is independent of age group.",
                "Unemployment status differs across age groups.",
                "Age Group; Employment",
                "Age or employment data are missing.")

    # Gender and employment
    if COL_GENDER in df.columns and COL_EMPLOYMENT in df.columns:
        ct = pd.crosstab(df[COL_GENDER].dropna(), df[COL_EMPLOYMENT].dropna())
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi = scipy_stats.chi2_contingency(ct)
            valid = bool(np.mean(chi[3] >= 5) >= 0.80) and bool(np.all(chi[3] >= 1))
            if valid:
                conclusion = "Reject H0" if chi[1] < alpha else "Fail to Reject H0"
                add("Gender and Employment",
                    "Employment status is independent of gender.",
                    "Employment status differs across gender groups.",
                    f"{COL_GENDER}; {COL_EMPLOYMENT}",
                    "Chi-square test of association",
                    f"Chi-square statistic = {chi[0]:.3f}; table size = {ct.shape[0]} x {ct.shape[1]}",
                    chi[1], conclusion,
                    "A statistically significant association was found in this sample."
                    if chi[1] < alpha
                    else "No statistically significant association was detected.")
            else:
                add("Gender and Employment",
                    "Employment status is independent of gender.",
                    "Employment status differs across gender groups.",
                    f"{COL_GENDER}; {COL_EMPLOYMENT}",
                    "Chi-square test of association",
                    "Chi-square assumptions are not adequately met (expected counts are too small).",
                    valid=False,
                    interpretation="Use larger samples or combine sparse gender categories.")
        else:
            missing("Gender and Employment",
                    "Employment status is independent of gender.",
                    "Employment status differs across gender groups.",
                    "Gender; Employment",
                    "At least two gender and employment categories are required.")
    else:
        missing("Gender and Employment",
                "Employment status is independent of gender.",
                "Employment status differs across gender groups.",
                "Gender; Employment",
                "Gender or employment data are missing.")

    # Income across age groups
    if COL_AGE_GROUP in df.columns and COL_INCOME in df.columns:
        age_income = [
            pd.to_numeric(g[COL_INCOME], errors="coerce").dropna()
            for _, g in df.groupby(COL_AGE_GROUP)
            if len(pd.to_numeric(g[COL_INCOME], errors="coerce").dropna()) >= 2
        ]
        if len(age_income) >= 2:
            test = scipy_stats.f_oneway(*age_income)
            conclusion = "Reject H0" if test.pvalue < alpha else "Fail to Reject H0"
            add("Income across Age Groups",
                "Mean income is equal across age groups.",
                "Mean income differs across at least two age groups.",
                f"{COL_AGE_GROUP}; {COL_INCOME}",
                "One-way ANOVA",
                f"{len(age_income)} age groups with sufficient samples; "
                f"F statistic = {test.statistic:.3f}",
                test.pvalue, conclusion,
                "The sample provides evidence that mean income differs across age groups."
                if test.pvalue < alpha
                else "The sample does not provide sufficient evidence of a difference across age groups.")
        else:
            missing("Income across Age Groups",
                    "Mean income is equal across age groups.",
                    "Mean income differs across at least two age groups.",
                    "Age Group; Income",
                    "At least two age groups with valid income samples are required.")
    else:
        missing("Income across Age Groups",
                "Mean income is equal across age groups.",
                "Mean income differs across at least two age groups.",
                "Age Group; Income",
                "Age or income data are missing.")

    # Region and employment
    if COL_REGION in df.columns and COL_EMPLOYMENT in df.columns:
        ct = pd.crosstab(df[COL_REGION].dropna(), df[COL_EMPLOYMENT].dropna())
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi = scipy_stats.chi2_contingency(ct)
            valid = bool(np.mean(chi[3] >= 5) >= 0.80) and bool(np.all(chi[3] >= 1))
            if valid:
                conclusion = "Reject H0" if chi[1] < alpha else "Fail to Reject H0"
                add("Region and Employment",
                    "Employment status is independent of region.",
                    "Employment status differs across regions.",
                    f"{COL_REGION}; {COL_EMPLOYMENT}",
                    "Chi-square test of association",
                    f"Chi-square statistic = {chi[0]:.3f}; table size = {ct.shape[0]} x {ct.shape[1]}",
                    chi[1], conclusion,
                    "A statistically significant regional association was found."
                    if chi[1] < alpha
                    else "No statistically significant regional association was detected.")
            else:
                add("Region and Employment",
                    "Employment status is independent of region.",
                    "Employment status differs across regions.",
                    f"{COL_REGION}; {COL_EMPLOYMENT}",
                    "Chi-square test of association",
                    "Chi-square assumptions are not adequately met (expected counts are too small).",
                    valid=False,
                    interpretation="Use larger regional samples or combine sparse regions.")
        else:
            missing("Region and Employment",
                    "Employment status is independent of region.",
                    "Employment status differs across regions.",
                    "Region; Employment",
                    "At least two regions and two employment statuses are required.")
    else:
        missing("Region and Employment",
                "Employment status is independent of region.",
                "Employment status differs across regions.",
                "Region; Employment",
                "Region or employment data are missing.")

    # Education and income
    if COL_EDUCATION in df.columns and COL_INCOME in df.columns:
        edu_income = [
            pd.to_numeric(g[COL_INCOME], errors="coerce").dropna()
            for _, g in df.groupby(COL_EDUCATION)
            if len(pd.to_numeric(g[COL_INCOME], errors="coerce").dropna()) >= 2
        ]
        if len(edu_income) >= 2:
            test = scipy_stats.f_oneway(*edu_income)
            conclusion = "Reject H0" if test.pvalue < alpha else "Fail to Reject H0"
            add("Education and Income",
                "Mean income is equal across education levels.",
                "Mean income differs across education levels.",
                f"{COL_EDUCATION}; {COL_INCOME}",
                "One-way ANOVA",
                f"{len(edu_income)} education groups with sufficient samples; "
                f"F statistic = {test.statistic:.3f}",
                test.pvalue, conclusion,
                "The sample provides evidence that mean income differs across education levels."
                if test.pvalue < alpha
                else "The sample does not provide sufficient evidence of mean-income differences.")
        else:
            missing("Education and Income",
                    "Mean income is equal across education levels.",
                    "Mean income differs across education levels.",
                    "Education; Income",
                    "At least two education groups with valid income samples are required.")
    else:
        missing("Education and Income",
                "Mean income is equal across education levels.",
                "Mean income differs across education levels.",
                "Education; Income",
                "Education or income data are missing.")

    # Numerical correlation
    if COL_AGE in df.columns and COL_INCOME in df.columns:
        pair = df[[COL_AGE, COL_INCOME]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) >= 3:
            test = scipy_stats.pearsonr(pair[COL_AGE], pair[COL_INCOME])
            conclusion = "Reject H0" if test.pvalue < alpha else "Fail to Reject H0"
            add("Age and Income Relationship",
                "Age and income have no linear correlation.",
                "Age and income have a linear correlation.",
                f"{COL_AGE}; {COL_INCOME}",
                "Pearson correlation",
                f"Correlation coefficient r = {test.statistic:.3f}; n = {len(pair)}",
                test.pvalue, conclusion,
                "There is evidence of a linear relationship; correlation does not prove causation."
                if test.pvalue < alpha
                else "No statistically significant linear relationship was detected.")
        else:
            missing("Age and Income Relationship",
                    "Age and income have no linear correlation.",
                    "Age and income have a linear correlation.",
                    "Age; Income",
                    "At least three complete age-income records are required.")
    else:
        missing("Age and Income Relationship",
                "Age and income have no linear correlation.",
                "Age and income have a linear correlation.",
                "Age; Income",
                "Age or income data are missing.")

    return hypotheses


def get_possible_unemployment_hypotheses(df: pd.DataFrame) -> list[dict]:
    """Create clearly labelled assumptions from observed unemployment patterns."""
    if COL_EMPLOYMENT not in df.columns:
        return [{
            "title": "Employment pattern hypothesis",
            "pattern": "Employment status is unavailable.",
            "assumption": "No unemployment patterns can be assessed.",
        }]

    unemployed = df[df[COL_EMPLOYMENT].str.lower().str.strip() == "unemployed"]
    if unemployed.empty:
        return [{
            "title": "No unemployed records",
            "pattern": "No records are classified as unemployed.",
            "assumption": "There are no dataset observations from which to form an unemployment hypothesis.",
        }]

    hypotheses = []
    for col, label in [
        (COL_AGE_GROUP, "age group"),
        (COL_EDUCATION, "education level"),
        (COL_GENDER, "gender"),
        (COL_REGION, "region"),
    ]:
        if col not in df.columns:
            continue
        overall = df[col].dropna().value_counts()
        within = unemployed[col].dropna().value_counts()
        if overall.empty or within.empty:
            continue
        rates = (within / overall.reindex(within.index).fillna(0) * 100).dropna()
        if rates.empty:
            continue
        group = rates.idxmax()
        rate = float(rates.max())
        hypotheses.append({
            "title": f"{label.title()} Hypothesis",
            "pattern": f"The highest observed unemployed share by {label} is {group} at {rate:.1f}%.",
            "assumption": f"Unemployment may be associated with {label} differences, but this pattern is only an assumption and does not prove a cause.",
        })

    if COL_INCOME in df.columns:
        income = pd.to_numeric(unemployed[COL_INCOME], errors="coerce").dropna()
        all_income = pd.to_numeric(df[COL_INCOME], errors="coerce").dropna()
        if not income.empty and not all_income.empty:
            hypotheses.append({
                "title": "Income Hypothesis",
                "pattern": f"Median income among unemployed records is {income.median():,.0f}, compared with {all_income.median():,.0f} overall.",
                "assumption": "Lower observed income may be associated with unemployment, but it is not proof of why people are unemployed.",
            })

    return hypotheses
