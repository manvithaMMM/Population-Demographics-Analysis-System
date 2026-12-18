"""
data_processor.py
-----------------
Handles all data loading, validation, cleaning, and transformation logic
for the Population Demographics Analysis System.
"""

import pandas as pd
import numpy as np
from io import BytesIO


# ---------------------------------------------------------------------------
# Column name constants (canonical internal names after normalisation)
# ---------------------------------------------------------------------------
COL_AGE = "Age"
COL_GENDER = "Gender"
COL_INCOME = "Income"
COL_EDUCATION = "Education"
COL_EMPLOYMENT = "Employment"
COL_REGION = "Region"
COL_AGE_GROUP = "Age Group"

REQUIRED_COLUMNS = [COL_AGE, COL_GENDER, COL_INCOME, COL_EDUCATION, COL_EMPLOYMENT, COL_REGION]

# Age-group bucket boundaries (left-inclusive, right-exclusive except the last)
AGE_BINS = [0, 18, 25, 35, 45, 55, 65, 150]
AGE_LABELS = ["0-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_dataset(uploaded_file) -> pd.DataFrame:
    """
    Load a CSV or Excel file uploaded via Streamlit's file_uploader.
    Returns a raw DataFrame without any cleaning.
    Raises ValueError with a user-friendly message on failure.
    """
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            raise ValueError("Unsupported file format. Please upload a CSV or Excel file.")
    except Exception as exc:
        raise ValueError(f"Could not read the file: {exc}") from exc

    if df.empty:
        raise ValueError("The uploaded file contains no data.")

    return df


# ---------------------------------------------------------------------------
# Column mapping / normalisation
# ---------------------------------------------------------------------------

# Aliases that may appear in real-world datasets → canonical name
_COLUMN_ALIASES: dict[str, str] = {
    # Age
    "age": COL_AGE,
    "age_years": COL_AGE,
    "age (years)": COL_AGE,
    # Gender
    "gender": COL_GENDER,
    "sex": COL_GENDER,
    "gender/sex": COL_GENDER,
    # Income
    "income": COL_INCOME,
    "income_usd": COL_INCOME,
    "annual_income": COL_INCOME,
    "annual income": COL_INCOME,
    "income (usd)": COL_INCOME,
    "salary": COL_INCOME,
    "household_income": COL_INCOME,
    # Education
    "education": COL_EDUCATION,
    "education_level": COL_EDUCATION,
    "education level": COL_EDUCATION,
    "educational_attainment": COL_EDUCATION,
    # Employment
    "employment": COL_EMPLOYMENT,
    "employment_status": COL_EMPLOYMENT,
    "employment status": COL_EMPLOYMENT,
    "job_status": COL_EMPLOYMENT,
    "work_status": COL_EMPLOYMENT,
    # Region
    "region": COL_REGION,
    "state": COL_REGION,
    "province": COL_REGION,
    "district": COL_REGION,
    "city": COL_REGION,
    "area": COL_REGION,
    "location": COL_REGION,
    "zone": COL_REGION,
}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to canonical names using the alias map (case-insensitive)."""
    rename_map = {}
    for col in df.columns:
        canonical = _COLUMN_ALIASES.get(col.strip().lower())
        if canonical and canonical not in rename_map.values():
            rename_map[col] = canonical
    return df.rename(columns=rename_map)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_columns(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    Check that all required canonical columns are present.
    Returns (is_valid, list_of_missing_columns).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    return (len(missing) == 0, missing)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline:
      1. Normalise column names
      2. Coerce types
      3. Drop fully-duplicate rows
      4. Add Age Group column
    Does NOT drop rows with missing values — those are reported separately.
    """
    df = df.copy()
    df = _normalise_columns(df)

    # --- Age ---
    if COL_AGE in df.columns:
        df[COL_AGE] = pd.to_numeric(df[COL_AGE], errors="coerce")
        # Remove physiologically impossible values
        df.loc[(df[COL_AGE] < 0) | (df[COL_AGE] > 130), COL_AGE] = np.nan

    # --- Income ---
    if COL_INCOME in df.columns:
        df[COL_INCOME] = pd.to_numeric(df[COL_INCOME], errors="coerce")
        df.loc[df[COL_INCOME] < 0, COL_INCOME] = np.nan

    # --- Gender ---
    if COL_GENDER in df.columns:
        df[COL_GENDER] = df[COL_GENDER].astype(str).str.strip().str.capitalize()
        # Normalise common variants
        gender_map = {
            "M": "Male", "F": "Female",
            "Male": "Male", "Female": "Female",
            "Man": "Male", "Woman": "Female",
            "1": "Male", "2": "Female",
        }
        df[COL_GENDER] = df[COL_GENDER].map(lambda v: gender_map.get(v, v))

    # --- String columns: strip whitespace, title-case ---
    for col in [COL_EDUCATION, COL_EMPLOYMENT, COL_REGION]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()
            df[col] = df[col].replace("Nan", np.nan)

    # --- Duplicates ---
    df = df.drop_duplicates()

    # --- Age Group ---
    if COL_AGE in df.columns:
        df[COL_AGE_GROUP] = pd.cut(
            df[COL_AGE],
            bins=AGE_BINS,
            labels=AGE_LABELS,
            right=False,
        ).astype(str)
        df.loc[df[COL_AGE_GROUP] == "nan", COL_AGE_GROUP] = "Unknown"

    return df


# ---------------------------------------------------------------------------
# Quality report
# ---------------------------------------------------------------------------

def get_data_quality_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
    """
    Returns a dictionary with:
      - total_records
      - duplicate_rows      (removed during cleaning)
      - missing_by_column   (dict col -> count in cleaned df)
      - total_missing_cells
    """
    duplicates = int(raw_df.duplicated().sum())
    missing_by_col = clean_df[REQUIRED_COLUMNS].isnull().sum()
    missing_by_col = missing_by_col[missing_by_col > 0].to_dict()
    total_missing = int(clean_df[REQUIRED_COLUMNS].isnull().sum().sum())

    return {
        "total_records": len(raw_df),
        "clean_records": len(clean_df),
        "duplicate_rows": duplicates,
        "missing_by_column": missing_by_col,
        "total_missing_cells": total_missing,
        "completeness_pct": round(
            100 * (1 - total_missing / max(len(clean_df) * len(REQUIRED_COLUMNS), 1)), 2
        ),
    }


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def apply_filters(
    df: pd.DataFrame,
    age_range: tuple[int, int] | None = None,
    genders: list[str] | None = None,
    income_range: tuple[float, float] | None = None,
    regions: list[str] | None = None,
) -> pd.DataFrame:
    """
    Apply user-selected sidebar filters to the cleaned DataFrame.
    Each filter is optional — pass None to skip.
    """
    mask = pd.Series(True, index=df.index)

    if age_range and COL_AGE in df.columns:
        mask &= df[COL_AGE].between(age_range[0], age_range[1], inclusive="both")

    if genders and COL_GENDER in df.columns:
        mask &= df[COL_GENDER].isin(genders)

    if income_range and COL_INCOME in df.columns:
        mask &= df[COL_INCOME].between(income_range[0], income_range[1], inclusive="both")

    if regions and COL_REGION in df.columns:
        mask &= df[COL_REGION].isin(regions)

    return df[mask].copy()


# ---------------------------------------------------------------------------
# Statistical summaries
# ---------------------------------------------------------------------------

def compute_summary_stats(df: pd.DataFrame) -> dict:
    """
    Compute high-level statistical summary across the key numeric columns.
    Returns a dict of DataFrames / scalar values.
    """
    stats = {}

    # --- Population totals ---
    stats["total_population"] = len(df)

    # --- Gender distribution ---
    if COL_GENDER in df.columns:
        gender_counts = df[COL_GENDER].value_counts()
        stats["gender_distribution"] = gender_counts
        for label in ["Male", "Female"]:
            stats[f"{label.lower()}_count"] = int(gender_counts.get(label, 0))
        stats["gender_ratio"] = (
            round(stats["male_count"] / max(stats["female_count"], 1), 2)
        )

    # --- Age ---
    if COL_AGE in df.columns:
        age_valid = df[COL_AGE].dropna()
        stats["median_age"] = round(float(age_valid.median()), 1)
        stats["mean_age"] = round(float(age_valid.mean()), 1)
        stats["age_std"] = round(float(age_valid.std()), 1)

    # --- Income ---
    if COL_INCOME in df.columns:
        inc_valid = df[COL_INCOME].dropna()
        stats["median_income"] = round(float(inc_valid.median()), 2)
        stats["mean_income"] = round(float(inc_valid.mean()), 2)
        stats["income_std"] = round(float(inc_valid.std()), 2)

    # --- Age group distribution ---
    if COL_AGE_GROUP in df.columns:
        stats["age_group_distribution"] = (
            df[COL_AGE_GROUP]
            .value_counts()
            .reindex(AGE_LABELS + ["Unknown"], fill_value=0)
        )

    # --- Education distribution ---
    if COL_EDUCATION in df.columns:
        stats["education_distribution"] = df[COL_EDUCATION].value_counts()

    # --- Employment distribution ---
    if COL_EMPLOYMENT in df.columns:
        stats["employment_distribution"] = df[COL_EMPLOYMENT].value_counts()

    # --- Regional population ---
    if COL_REGION in df.columns:
        stats["region_population"] = df[COL_REGION].value_counts()

    return stats


# ---------------------------------------------------------------------------
# Regional comparison
# ---------------------------------------------------------------------------

def compute_regional_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame indexed by Region with columns:
      Population, Avg Age, Median Income, Male%, Female%, Employment Rate%
    """
    if COL_REGION not in df.columns:
        return pd.DataFrame()

    agg: dict = {"Population": (COL_REGION, "count")}
    if COL_AGE in df.columns:
        agg["Avg Age"] = (COL_AGE, "mean")
    if COL_INCOME in df.columns:
        agg["Median Income"] = (COL_INCOME, "median")

    regional = df.groupby(COL_REGION).agg(**agg).reset_index()
    regional = regional.rename(columns={COL_REGION: "Region"})

    # Gender breakdown per region
    if COL_GENDER in df.columns:
        gender_pct = (
            df.groupby([COL_REGION, COL_GENDER])
            .size()
            .unstack(fill_value=0)
        )
        total_per_region = gender_pct.sum(axis=1)
        for g in ["Male", "Female"]:
            if g in gender_pct.columns:
                gender_pct[f"{g}%"] = round(100 * gender_pct[g] / total_per_region, 1)
        pct_cols = [c for c in gender_pct.columns if c.endswith("%")]
        regional = regional.merge(
            gender_pct[pct_cols].reset_index().rename(columns={COL_REGION: "Region"}),
            on="Region",
            how="left",
        )

    # Employment rate per region
    if COL_EMPLOYMENT in df.columns:
        emp = df.copy()
        emp["_employed"] = emp[COL_EMPLOYMENT].str.lower().str.strip().isin(
            ["employed", "full-time", "part-time", "self-employed", "full time", "part time"]
        )
        emp_rate = emp.groupby(COL_REGION)["_employed"].mean().mul(100).round(1).reset_index()
        emp_rate.columns = ["Region", "Employment Rate%"]
        regional = regional.merge(emp_rate, on="Region", how="left")

    # Round numeric columns
    for col in regional.select_dtypes(include="float64").columns:
        regional[col] = regional[col].round(1)

    regional = regional.sort_values("Population", ascending=False).reset_index(drop=True)
    return regional


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Demographic Data")
    return buf.getvalue()
