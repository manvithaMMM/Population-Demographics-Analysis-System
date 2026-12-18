"""
Full validation test — Demographics Insights System v2.
Run with: python test_full_validation.py
"""
import sys, warnings, ast, traceback
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

PASS = 0
FAIL = 0

def run(label, fn):
    global PASS, FAIL
    try:
        fn()
        print(f"  OK  {label}")
        PASS += 1
    except Exception as e:
        print(f"  FAIL {label}: {e}")
        FAIL += 1

print("=" * 65)
print("FULL VALIDATION — Demographic Insights System")
print("=" * 65)

# -- Setup --
from utils.sample_data import generate_sample_dataframe
from utils.data_processor import clean_dataset, validate_columns, COL_INCOME, COL_EMPLOYMENT
df = clean_dataset(generate_sample_dataframe(n=600, seed=42))
print(f"\nDataset: {df.shape[0]} rows x {df.shape[1]} columns\n")

# [1] Visualization imports
print("[1] Visualization imports")
def v1():
    from utils.visualizations import (
        plot_gender_pie, plot_age_group_bar, plot_income_distribution,
        plot_income_by_region, plot_education_distribution, plot_employment_distribution,
        plot_regional_comparison, plot_age_income_scatter,
        plot_education_employment_heatmap, plot_income_by_education,
        plot_gender_by_region, plot_age_pyramid,
        plot_income_histogram_bins, plot_avg_income_by_age_group,
        plot_median_income_by_age_group, plot_income_boxplot_by_age_group,
        plot_employment_rate_by_age_group, plot_income_by_gender_bar,
        plot_gender_employment_comparison, plot_unemployment_reasons,
        plot_income_vs_education_scatter, plot_correlation_heatmap,
        plot_income_frequency_bar, plot_income_by_employment_bar,
        plot_story_age_group_distribution, plot_story_gender_distribution,
        plot_story_income_distribution, plot_story_income_measures,
        plot_story_income_by_age_group, plot_story_income_by_gender,
        plot_story_education_distribution, plot_story_employment_distribution,
        plot_story_employment_by_education, plot_story_regional_distribution,
    )
run("All 24 chart functions importable", v1)

# [2] ML imports
print("\n[2] ML module imports")
def v2():
    from utils.machine_learning import (
        SKLEARN_AVAILABLE, SPLIT_OPTIONS, REGRESSION_MODELS, CLASSIFICATION_MODELS,
        PROBLEM_REGRESSION, PROBLEM_CLASSIFICATION, METRIC_EXPLANATIONS,
        classify_columns, split_data, train_and_evaluate, compare_models,
        get_feature_importance, generate_ml_insights,
        plot_actual_vs_predicted, plot_confusion_matrix,
        plot_feature_importance, plot_model_comparison, plot_error_distribution,
    )
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn not available")
run("ML module + sklearn available", v2)

# [3] Statistics
print("\n[3] Statistical computations")
from utils.stats_engine import compute_full_stats, descriptive_stats
full_stats = compute_full_stats(df)

def v3a():
    d = full_stats["age_descriptive"]
    if d.get("count", 0) == 0: raise ValueError("empty")
run("Age descriptive stats", v3a)

def v3b():
    d = full_stats["income_descriptive"]
    if d.get("count", 0) == 0: raise ValueError("empty")
run("Income descriptive stats", v3b)

def v3c():
    t = full_stats["income_by_age_group"]
    if t is None or len(t) == 0: raise ValueError("empty age group table")
run("Income by age group", v3c)

def v3d():
    t = full_stats["income_by_gender"]
    if t is None or len(t) == 0: raise ValueError("empty gender table")
run("Income by gender", v3d)

def v3e():
    t = full_stats["income_freq_df"]
    if t is None or len(t) == 0: raise ValueError("empty freq bins")
run("Income frequency bins", v3e)

def v3f():
    t = full_stats["employment_analysis"]
    if t.get("employed_count", 0) == 0: raise ValueError("no employed")
run("Employment analysis", v3f)

def v3g():
    positive_df = df.assign(Income=[0 if i % 2 == 0 else 25000 for i in range(len(df))])
    result = descriptive_stats(positive_df["Income"], label="Income")
    if result["mode"] != 25000:
        raise ValueError("positive-income mode rule failed")
run("Positive-income mode excludes zeros", v3g)

def v3h():
    from utils.stats_engine import compute_statistical_hypotheses
    hypotheses = compute_statistical_hypotheses(df)
    titles = [item["title"] for item in hypotheses]
    if "Gender and Income" in titles:
        raise ValueError("Gender and Income hypothesis card was not removed")
run("Gender and Income hypothesis removed", v3h)

# [4] Issue detection
print("\n[4] Issue detection")
from utils.problem_identifier import identify_problems
issues = identify_problems(df)
def v4a():
    if len(issues) == 0: raise ValueError("no issues found")
run("Issues detected", v4a)
def v4b():
    for i in issues:
        for k in ["name","evidence","affected_count","severity"]:
            if k not in i: raise ValueError(f"Issue missing key: {k}")
run("Issues have required fields", v4b)

# [5] Story generation
print("\n[5] Story and insights")
from utils.story_generator import generate_story, generate_insights
story    = generate_story(df, issues)
insights = generate_insights(df, full_stats)
def v5a():
    for k in ["population","economic","education","employment","problems","conclusion"]:
        if k not in story: raise ValueError(f"Missing section: {k}")
        if len(story[k]) < 20: raise ValueError(f"Section too short: {k}")
run("Story has all sections", v5a)
def v5b():
    if len(insights) == 0: raise ValueError("no insights")
run("Insights generated", v5b)

# [6] Reports
print("\n[6] Report generation")
from utils.report_generator import generate_excel_report, generate_csv_summary
def v6a():
    b = generate_excel_report(df, full_stats, issues, story, insights)
    if len(b) < 5000: raise ValueError("too small")
run("Excel report generated", v6a)
def v6b():
    b = generate_csv_summary(df, full_stats, issues)
    if len(b) < 50: raise ValueError("too small")
run("CSV summary generated", v6b)

# [7] ML Regression
print("\n[7] ML Regression")
from utils.machine_learning import (
    split_data, train_and_evaluate, get_feature_importance,
    compare_models, generate_ml_insights as ml_insights_fn,
    PROBLEM_REGRESSION, PROBLEM_CLASSIFICATION,
    REGRESSION_MODELS, CLASSIFICATION_MODELS,
)
features_reg = [c for c in df.columns if c != COL_INCOME][:5]
X_tr, X_te, y_tr, y_te = split_data(df, features_reg, COL_INCOME, test_size=0.20)

def v7a():
    if len(set(X_tr.index) & set(X_te.index)) > 0:
        raise ValueError("data leakage!")
run("No train/test index overlap (no leakage)", v7a)

for mname, mkey in REGRESSION_MODELS.items():
    def _vr(mk=mkey, mn=mname):
        r = train_and_evaluate(X_tr, X_te, y_tr, y_te, mk, PROBLEM_REGRESSION)
        if "R2" not in r: raise ValueError(f"R2 missing for {mn}")
        if "MAE" not in r: raise ValueError(f"MAE missing for {mn}")
    run(f"Regression: {mname}", _vr)

# [8] ML Classification
print("\n[8] ML Classification")
features_cls = [c for c in df.columns if c != COL_EMPLOYMENT][:5]
X_tr_c, X_te_c, y_tr_c, y_te_c = split_data(
    df, features_cls, COL_EMPLOYMENT, test_size=0.20, stratify=False
)
for mname, mkey in CLASSIFICATION_MODELS.items():
    def _vc(mk=mkey, mn=mname):
        r = train_and_evaluate(X_tr_c, X_te_c, y_tr_c, y_te_c, mk, PROBLEM_CLASSIFICATION)
        if "Accuracy" not in r: raise ValueError(f"Accuracy missing for {mn}")
        if "confusion_matrix" not in r: raise ValueError(f"CM missing for {mn}")
    run(f"Classification: {mname}", _vc)

# [9] Split ratios
print("\n[9] Train-test splits")
total_valid = df.dropna(subset=[COL_INCOME]).shape[0]
for ratio, ts in [("80/20", 0.20), ("75/25", 0.25), ("70/30", 0.30)]:
    def _vs(r=ratio, t=ts):
        Xtr2, Xte2, _, _ = split_data(df, features_reg, COL_INCOME, test_size=t)
        expected = round(total_valid * t)
        if abs(len(Xte2) - expected) > 10:
            raise ValueError(f"Split {r}: got {len(Xte2)}, expected ~{expected}")
    run(f"Split {ratio}", _vs)

# [10] Feature importance
print("\n[10] Feature importance")
def v10():
    r  = train_and_evaluate(X_tr, X_te, y_tr, y_te, "random_forest", PROBLEM_REGRESSION)
    fi = get_feature_importance(r)
    if fi.empty: raise ValueError("empty importance for RF")
    if "Importance" not in fi.columns: raise ValueError("no Importance col")
run("Random Forest feature importance", v10)

# [11] Model comparison
print("\n[11] Model comparison")
def v11():
    results = compare_models(X_tr, X_te, y_tr, y_te, PROBLEM_REGRESSION)
    valid = [r for r in results if "error" not in r]
    if len(valid) == 0: raise ValueError("all models failed in comparison")
run("Compare all regression models", v11)

# [12] ML insights
print("\n[12] ML insights")
def v12():
    r  = train_and_evaluate(X_tr, X_te, y_tr, y_te, "random_forest", PROBLEM_REGRESSION)
    fi = get_feature_importance(r)
    ins = ml_insights_fn(r, fi, COL_INCOME)
    if len(ins) == 0: raise ValueError("no ML insights")
run("ML insights generation", v12)

# [13] Data Story visual findings
print("\n[13] Data Story visual findings")
def v13_story():
    from utils.visualizations import (
        plot_story_age_group_distribution, plot_story_gender_distribution,
        plot_story_income_distribution, plot_story_income_measures,
        plot_story_income_by_age_group, plot_story_income_by_gender,
        plot_story_education_distribution, plot_story_employment_distribution,
        plot_story_employment_by_education, plot_story_regional_distribution,
    )
    for chart in (
        plot_story_age_group_distribution(df),
        plot_story_gender_distribution(df),
        plot_story_income_distribution(df),
        plot_story_income_measures(df),
        plot_story_income_by_age_group(df),
        plot_story_income_by_gender(df),
        plot_story_education_distribution(df),
        plot_story_employment_distribution(df),
        plot_story_employment_by_education(df),
        plot_story_regional_distribution(df),
    ):
        if chart is None:
            raise ValueError("A Data Story chart returned None")
run("All Data Story charts render", v13_story)

# [13] app.py syntax
print("\n[14] Syntax checks")
def v13a():
    with open("app.py", encoding="utf-8") as f:
        ast.parse(f.read())
run("app.py syntax OK", v13a)

for fname in ["utils/machine_learning.py", "utils/stats_engine.py",
              "utils/problem_identifier.py", "utils/story_generator.py",
              "utils/report_generator.py", "utils/visualizations.py"]:
    def _vsyn(fn=fname):
        with open(fn, encoding="utf-8") as f:
            ast.parse(f.read())
    run(f"{fname} syntax OK", _vsyn)

# Summary
print("\n" + "=" * 65)
print(f"RESULTS:  {PASS} passed  |  {FAIL} failed")
print("=" * 65)
if FAIL == 0:
    print("ALL TESTS PASSED")
else:
    print(f"{FAIL} FAILED")
    sys.exit(1)
