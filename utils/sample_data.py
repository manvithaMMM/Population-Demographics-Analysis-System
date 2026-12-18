"""
sample_data.py
--------------
Generates a realistic synthetic demographic dataset for demonstration purposes.
Run this module directly to create a sample CSV file:

    python utils/sample_data.py

Or call generate_sample_dataframe() to get an in-memory DataFrame.
"""

import numpy as np
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REGIONS = [
    "North Region", "South Region", "East Region", "West Region",
    "Central Region", "Coastal Region", "Highlands Region", "Urban District",
]

EDUCATION_LEVELS = [
    "No Formal Education", "Primary School", "Secondary School",
    "High School Diploma", "Some College", "Associate Degree",
    "Bachelor's Degree", "Master's Degree", "Doctoral Degree",
]

EMPLOYMENT_STATUSES = [
    "Employed", "Unemployed", "Self-Employed", "Student",
    "Retired", "Homemaker", "Disabled",
]

# Rough income distributions per education tier (mean, std) in USD
_EDU_INCOME = {
    "No Formal Education":  (12000, 4000),
    "Primary School":       (16000, 5000),
    "Secondary School":     (22000, 6000),
    "High School Diploma":  (30000, 8000),
    "Some College":         (36000, 9000),
    "Associate Degree":     (42000, 10000),
    "Bachelor's Degree":    (58000, 15000),
    "Master's Degree":      (78000, 18000),
    "Doctoral Degree":      (95000, 22000),
}

_EDU_AGE_MIN = {
    "No Formal Education":  5,
    "Primary School":       10,
    "Secondary School":     14,
    "High School Diploma":  17,
    "Some College":         18,
    "Associate Degree":     19,
    "Bachelor's Degree":    21,
    "Master's Degree":      23,
    "Doctoral Degree":      27,
}


def generate_sample_dataframe(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic demographic dataset with realistic distributions.

    Parameters
    ----------
    n    : Number of records to generate.
    seed : Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns:
        Age, Gender, Income, Education, Employment, Region
    """
    rng = np.random.default_rng(seed)

    # --- Education ---
    edu_weights = np.array([2, 5, 10, 18, 10, 8, 25, 14, 8], dtype=float)
    edu_weights /= edu_weights.sum()
    education = rng.choice(EDUCATION_LEVELS, size=n, p=edu_weights)

    # --- Age (dependent on education minimum age) ---
    ages = []
    for edu in education:
        min_age = _EDU_AGE_MIN[edu]
        age = int(rng.normal(loc=min_age + 15, scale=12))
        age = max(min_age, min(age, 100))
        ages.append(age)
    ages = np.array(ages)

    # --- Gender (slight realistic imbalance) ---
    gender = rng.choice(["Male", "Female"], size=n, p=[0.495, 0.505])

    # --- Income (dependent on education; working-age only gets income) ---
    incomes = []
    for i, edu in enumerate(education):
        mean, std = _EDU_INCOME[edu]
        # Women earn slightly less on average in this simulated scenario (reflects real-world gap)
        gender_factor = 0.88 if gender[i] == "Female" else 1.0
        # Age-income curve: peaks around 45-55
        age_factor = 1 + 0.012 * ages[i] - 0.0001 * (ages[i] ** 2) + 0.000005 * (ages[i] ** 3)
        age_factor = max(0.3, min(age_factor, 1.4))
        raw = rng.normal(mean * gender_factor * age_factor, std)
        incomes.append(max(0, round(raw, 2)))
    incomes = np.array(incomes)

    # People below 18 or retired have near-zero income
    for i in range(n):
        if ages[i] < 18:
            incomes[i] = 0.0
        elif employment_status_for(education[i], ages[i], rng) == "Retired":
            incomes[i] = max(0, round(rng.normal(18000, 5000), 2))

    # --- Employment (dependent on age and education) ---
    employment = np.array([
        employment_status_for(education[i], ages[i], rng) for i in range(n)
    ])

    # --- Region (uniform with slight population weighting) ---
    region_weights = np.array([18, 15, 14, 13, 12, 10, 10, 8], dtype=float)
    region_weights /= region_weights.sum()
    region = rng.choice(REGIONS, size=n, p=region_weights)

    # --- Introduce ~3% missing values for realism ---
    for col_arr in [ages, incomes, gender, education, employment, region]:
        miss_idx = rng.choice(n, size=int(0.03 * n), replace=False)
        if isinstance(col_arr, np.ndarray) and col_arr.dtype.kind in ("U", "O"):
            col_arr[miss_idx] = ""
        elif isinstance(col_arr, np.ndarray):
            col_arr = col_arr.astype(float)
            col_arr[miss_idx] = np.nan

    # --- Introduce ~1% duplicates for realism ---
    dup_idx = rng.choice(n, size=int(0.01 * n), replace=False)

    df = pd.DataFrame({
        "Age":        ages,
        "Gender":     gender,
        "Income":     incomes,
        "Education":  education,
        "Employment": employment,
        "Region":     region,
    })

    # Replace empty strings with NaN
    df.replace("", np.nan, inplace=True)

    # Add duplicates
    dups = df.iloc[dup_idx].copy()
    df = pd.concat([df, dups], ignore_index=True)

    return df


def employment_status_for(education: str, age: int, rng: np.random.Generator) -> str:
    """Determine a realistic employment status given education and age."""
    if age < 16:
        return "Student"
    if age >= 65:
        return rng.choice(["Retired", "Employed"], p=[0.80, 0.20])
    if age < 22 and education in ("High School Diploma", "Some College", "Associate Degree",
                                   "Bachelor's Degree"):
        return rng.choice(["Student", "Employed", "Unemployed"], p=[0.50, 0.40, 0.10])

    # Working-age adults
    base_emp_rate = 0.72
    edu_boost = {
        "Bachelor's Degree": 0.10,
        "Master's Degree": 0.12,
        "Doctoral Degree": 0.13,
        "Associate Degree": 0.05,
        "No Formal Education": -0.15,
        "Primary School": -0.12,
    }
    emp_rate = base_emp_rate + edu_boost.get(education, 0.0)
    emp_rate = max(0.1, min(emp_rate, 0.95))

    statuses = ["Employed", "Self-Employed", "Unemployed", "Homemaker", "Student"]
    weights  = [emp_rate * 0.70, emp_rate * 0.20, 1 - emp_rate, 0.04, 0.03]
    # Normalise
    total_w = sum(weights)
    weights = [w / total_w for w in weights]
    return rng.choice(statuses, p=weights)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    output_path = Path(__file__).parent.parent / "sample_demographic_data.csv"

    print(f"Generating {n} records ...")
    df = generate_sample_dataframe(n=n)
    df.to_csv(output_path, index=False)
    print(f"Saved to: {output_path}")
    print(df.describe())
