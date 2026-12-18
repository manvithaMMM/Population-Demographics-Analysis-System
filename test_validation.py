"""
Validation test for the upgraded Population Demographics Statistical Analysis System.
Run with: python test_validation.py
"""
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

print("=" * 60)
print("VALIDATION TEST — Demographics Statistical Analysis System")
print("=" * 60)

# 1. Data pipeline
print("\n[1] Data pipeline...")
from utils.sample_data import generate_sample_dataframe
from utils.data_processor import (
    clean_dataset, validate_columns, compute_summary_stats,
    compute_regional_stats,
)
df_raw   = generate_sample_dataframe(n=500, seed=1)
df_clean = clean_dataset(df_raw)
valid, missing = validate_columns(df_clean)
assert valid, f"Validation failed: missing {missing}"
print(f"    Shape: {df_clean.shape} | Valid: {valid}")

# 2. compute_full_stats
print("\n[2] compute_full_stats...")
from utils.stats_engine import compute_full_stats
full_stats = compute_full_stats(df_clean)

age_desc = full_stats.get("age_descriptive", {})
inc_desc = full_stats.get("income_descriptive", {})
assert age_desc.get("count", 0) > 0, "Age descriptive stats missing"
assert inc_desc.get("count", 0) > 0, "Income descriptive stats missing"
print(f"    Age  mean={age_desc['mean']}, median={age_desc['median']}, mode={age_desc['mode']}")
print(f"    Inc  mean={inc_desc['mean']}, median={inc_desc['median']}, std={inc_desc['std']}")
print(f"    Inc  q1={inc_desc['q1']}, q3={inc_desc['q3']}, iqr={inc_desc['iqr']}")

# Positive-income mode must exclude zero records.
zero_mode_df = df_clean.copy()
zero_mode_df["Income"] = [0 if i % 3 == 0 else v for i, v in enumerate(df_clean["Income"])]
from utils.stats_engine import descriptive_stats
zero_mode_stats = descriptive_stats(zero_mode_df["Income"], label="Income")
positive_values = zero_mode_df.loc[zero_mode_df["Income"] > 0, "Income"]
assert zero_mode_stats["mode"] == round(float(positive_values.mode().iloc[0]), 2)

ag = full_stats.get("income_by_age_group")
assert ag is not None and len(ag) > 0, "Age group income table empty"
print(f"    Age group income rows: {len(ag)}")

gd = full_stats.get("income_by_gender")
assert gd is not None and len(gd) > 0, "Gender income table empty"
print(f"    Gender income rows: {len(gd)}")

freq = full_stats.get("income_freq_df")
assert freq is not None and len(freq) > 0, "Income frequency bins empty"
print(f"    Income freq bins: {len(freq)}")

emp_analysis = full_stats.get("employment_analysis", {})
assert emp_analysis.get("employed_count", 0) > 0, "Employment analysis failed"
print(f"    Employment rate: {emp_analysis['employment_pct']}%  |  Unemployment: {emp_analysis['unemployment_pct']}%")

# 3. Issue detection
print("\n[3] identify_problems...")
from utils.problem_identifier import identify_problems
issues = identify_problems(df_clean)
print(f"    Issues found: {len(issues)}")
for iss in issues:
    print(f"    [{iss['severity'].upper()}] {iss['name']}: {iss['affected_pct']}% affected")
    assert iss.get("evidence"), f"Issue '{iss['name']}' has no evidence"
    assert iss.get("suggested_solutions"), f"Issue '{iss['name']}' has no solutions"

# 4. Story generation
print("\n[4] generate_story...")
from utils.story_generator import generate_story, generate_insights
story = generate_story(df_clean, issues)
expected_keys = ["population", "economic", "education", "employment", "problems", "affected", "solutions", "conclusion"]
for k in expected_keys:
    assert k in story, f"Story missing section: {k}"
    assert len(story[k]) > 50, f"Story section '{k}' is too short"
    print(f"    [{k}]: {len(story[k])} chars")

# 5. AI Insights
print("\n[5] generate_insights...")
insights = generate_insights(df_clean, full_stats)
assert len(insights) > 0, "No insights generated"
print(f"    Insights generated: {len(insights)}")
for ins in insights[:5]:
    assert ins.get("title"), "Insight missing title"
    assert ins.get("evidence"), "Insight missing evidence"
    print(f"    - {ins['title']}")

# 6. Excel report
print("\n[6] generate_excel_report...")
from utils.report_generator import generate_excel_report, generate_csv_summary
excel_bytes = generate_excel_report(df_clean, full_stats, issues, story, insights)
assert len(excel_bytes) > 1000, "Excel report suspiciously small"
print(f"    Excel size: {len(excel_bytes):,} bytes")

# 7. CSV summary
print("\n[7] generate_csv_summary...")
csv_bytes = generate_csv_summary(df_clean, full_stats, issues)
assert len(csv_bytes) > 100, "CSV summary suspiciously small"
print(f"    CSV size: {len(csv_bytes):,} bytes")

# 9. Visualizations (smoke test — check no crash)
print("\n[9] Visualizations smoke test...")
from utils.visualizations import (
    plot_income_histogram_bins, plot_avg_income_by_age_group,
    plot_median_income_by_age_group, plot_income_boxplot_by_age_group,
    plot_employment_rate_by_age_group, plot_income_by_gender_bar,
    plot_gender_employment_comparison, plot_unemployment_reasons,
    plot_income_vs_education_scatter, plot_correlation_heatmap,
    plot_income_frequency_bar, plot_income_by_employment_bar,
)
import pandas as pd

bin_edges = full_stats.get("income_bin_edges", [])
fig = plot_income_histogram_bins(df_clean, bin_edges=bin_edges)
assert fig is not None, "plot_income_histogram_bins failed"

fig = plot_avg_income_by_age_group(ag)
assert fig is not None, "plot_avg_income_by_age_group failed"

fig = plot_median_income_by_age_group(ag)
assert fig is not None, "plot_median_income_by_age_group failed"

fig = plot_income_boxplot_by_age_group(df_clean)
assert fig is not None, "plot_income_boxplot_by_age_group failed"

emp_by_age = emp_analysis.get("employment_by_age_group", pd.DataFrame())
if not emp_by_age.empty:
    fig = plot_employment_rate_by_age_group(emp_by_age)
    assert fig is not None, "plot_employment_rate_by_age_group failed"

fig = plot_income_by_gender_bar(gd)
assert fig is not None, "plot_income_by_gender_bar failed"

fig = plot_gender_employment_comparison(df_clean)
assert fig is not None, "plot_gender_employment_comparison failed"

fig = plot_income_vs_education_scatter(df_clean)
assert fig is not None, "plot_income_vs_education_scatter failed"

fig = plot_correlation_heatmap(df_clean)
assert fig is not None, "plot_correlation_heatmap failed"

fig = plot_income_frequency_bar(freq)
assert fig is not None, "plot_income_frequency_bar failed"

emp_inc = full_stats.get("income_by_employment", pd.DataFrame())
if not emp_inc.empty:
    fig = plot_income_by_employment_bar(emp_inc)
    assert fig is not None, "plot_income_by_employment_bar failed"

print("    All chart functions ran without errors")

print("\n" + "=" * 60)
print("ALL TESTS PASSED")
print("=" * 60)
