# Population Demographics Statistical Analysis and Decision Support System
## Project Plan

### Version 2.0 — Full Upgrade

---

## Overview

This application is a full-stack **Population Demographics Statistical Analysis
and Decision Support System** built with Streamlit. It goes beyond basic
visualisation to identify real-world demographic, social, and economic problems
from uploaded datasets and generate data-driven insights, stories, and reports.

---

## Architecture

```
app.py                          ← Main entry point, routing, dashboard
utils/
  data_processor.py             ← Loading, cleaning, validation, filtering, summaries
  visualizations.py             ← All chart/graph functions (24 charts total)
  components.py                 ← UI components: CSS, metric cards, section headers
  sample_data.py                ← Synthetic dataset generator
  stats_engine.py               ← Statistical analysis engine (NEW)
  problem_identifier.py         ← Social/economic issue detector (NEW)
  story_generator.py            ← Automatic data storytelling + AI insights (NEW)
  report_generator.py           ← Excel / CSV report generator (NEW)
auth.py                         ← Session auth helpers
database.py                     ← SQLite schema init and user management
login_page.py                   ← Login page UI
register_page.py                ← Registration page UI
admin_panel.py                  ← Admin user management panel
```

---

## Dashboard Tabs

| Tab | Purpose |
|-----|---------|
| 🏠 Overview | Population summary, 4 key charts, key insights |
| 📐 Statistics | Full descriptive statistics: mean/median/mode/std/variance/quartiles/skewness |
| ⚧ Gender | Gender distribution, population pyramid, employment by gender, income by gender |
| 🎂 Age | Age distribution, age group table, age-income scatter, age group analysis |
| 💰 Income | Income histogram, frequency distribution, region/education/employment income comparisons |
| 📊 Age–Income | Average income, median income, box plot, employment rate — all by age group |
| 🎓 Education | Education distribution, income vs education scatter, heatmap, income by education table |
| 💼 Employment | Employment metrics, by age/gender/education, unemployment reasons handling |
| ⚠️ Issues | Identified social and economic issues with evidence, affected counts, solutions |
| 📖 Data Story | 8-section auto-generated demographic narrative |
| 💡 AI Insights | Statistical insights with findings, evidence, affected group, recommendations |
| 🧪 Statistical Hypotheses | Dataset-derived H0/H1 tests, p-values, conclusions, and interpretations |
| 🗺️ Region | Regional population and income comparison, gender by region |
| 📋 Data | Interactive data table with download buttons |
| 🔍 Quality | Data quality metrics, missing values, duplicate detection |

---

## Statistical Analyses

### Descriptive Statistics (stats_engine.py)
- Mean, Median, Mode, Std Dev, Variance, Min, Max, Range
- Q1, Q3, IQR, P10, P90
- Skewness, Kurtosis
- Applied to: Age, Income

### Cross-Group Income Analysis
- Income by Age Group (mean, median, mode, std, min, max, Q1, Q3)
- Income by Gender (mean, median, mode, std, min, max)
- Income by Education Level
- Income by Employment Status
- Income by Region

### Age Group Analysis
- Count, Mean Income, Median Income, Mode Income
- Employment Rate %, Unemployment Rate %
- Top Education Level

### Gender Analysis
- Distribution, employment rate, education breakdown by gender

### Education Analysis
- Distribution, income by education, employment rate by education

### Employment Analysis
- Employment/unemployment counts and rates
- Breakdown by age group, gender, education
- Income by employment status
- Unemployment reason detection (if column exists)

### Income Distribution
- Automatic data-driven bin boundaries
- Frequency table (count + percentage)
- Histogram with mean/median annotations

---

## Social and Economic Issue Detection (problem_identifier.py)

Detectors identify issues from observed statistics:
1. Low Educational Attainment
2. Unemployment
3. Low Income Population
4. Income Inequality (Gini coefficient approximation)
5. Gender-Based Income Disparity
6. Education–Employment Gap
7. Youth Unemployment
8. Low Income Among Elderly Population

Each issue provides:
- Statistical evidence (actual numbers from data)
- Affected count and percentage
- Most affected demographic group
- Explanation (carefully distinguishes correlation from causation)
- Suggested solutions
- Severity: high / medium / low

---

## Automatic Data Storytelling (story_generator.py)

8 auto-generated sections per upload:
- A. Population Overview
- B. Economic Situation
- C. Education Situation
- D. Employment Situation
- E. Major Problems Identified
- F. Most Affected Groups
- G. Suggested Solutions
- H. Final Conclusion

All text is generated from actual dataset values — no hardcoded narratives.

---

## AI-Based Insights (story_generator.py → generate_insights)

Insight topics:
- Highest/lowest earning age group (by mean and by median separately)
- Gender income comparison (median and mean)
- Education level with highest/lowest income
- Age group with highest unemployment
- Gender with highest employment rate
- Most common income range
- Income distribution skewness signal

Each insight includes: title, finding, statistical evidence, affected group, recommendation.

---

## Report Generation (report_generator.py)

### Excel Report (always available)
Sheets:
1. Overview — dataset summary + age and income descriptive statistics
2. Income by Age Group
3. Income by Gender
4. Income by Education
5. Income by Employment
6. Age Group Analysis
7. Income Frequency Distribution
8. Social & Economic Issues
9. Insights
10. Data Story
11. Cleaned Data (up to 5,000 rows)

### CSV Summary
Single CSV combining all analysis tables.

---

## Visualizations (24 charts — visualizations.py)

**Original (upgraded styling):**
1. Gender donut chart
2. Age group bar chart
3. Income distribution histogram + KDE (Matplotlib)
4. Income by region box plot
5. Education distribution horizontal bar
6. Employment status donut
7. Regional comparison (dual-axis bar + line)
8. Age–income scatter (LOWESS)
9. Education × employment heatmap (Matplotlib)
10. Income by education violin + box
11. Gender by region stacked bar
12. Population pyramid (Matplotlib)

**New:**
13. Income histogram with custom bins + mean/median lines
14. Average income by age group (bar)
15. Median income by age group (bar)
16. Income box plot by age group
17. Employment & unemployment rate by age group (grouped bar)
18. Income by gender (mean vs median grouped bar)
19. Gender employment comparison (100% stacked bar)
20. Unemployment reasons bar chart
21. Income vs education scatter/strip chart
22. Correlation heatmap (Matplotlib, RdYlBu)
23. Income frequency distribution bar
24. Income by employment status (mean + median grouped bar)

---

## Design Principles

- Professional statistical analytics theme
- Chart backgrounds: `#f0f4f8` (light blue-grey)
- Page background: `#ffffff`
- 12-colour categorical palette — no two adjacent categories share a colour
- All charts: title (centred), axis labels, value annotations, tooltips
- Short statistical interpretation below each chart
- Responsive layout (Streamlit wide mode)
- High-contrast text (`#1f2328`) on light backgrounds

---

## Data Validation

- Column name normalisation with 20+ alias mappings
- Numeric coercion for Age and Income
- Physiologically impossible age values removed (< 0 or > 130)
- Negative income values removed
- Gender normalisation (M→Male, F→Female, etc.)
- Duplicate row removal
- Missing value tracking and reporting
- Division-by-zero prevention throughout
- Group size shown alongside all statistics
- Columns not present → analysis skipped with clear message

---

## Key Design Decisions

- All statistics are computed from the uploaded dataset — no hardcoded values
- Correlation ≠ causation: clearly stated in every relevant section
- Unemployment reasons: if not in dataset, clearly stated + hypotheses labelled
- Mean vs median: always shown separately and explained
- Advanced stats cached by filtered DataFrame hash to avoid re-computation
- New modules (stats_engine, problem_identifier, etc.) are separate files
  to keep app.py clean and testable

---

## Running the Application

```bash
pip install -r requirements.txt
streamlit run app.py
```

Default admin credentials: `admin` / `admin123` (change after first login)

---


*Last updated: Version 2.0 — Full Statistical Analysis Upgrade*
