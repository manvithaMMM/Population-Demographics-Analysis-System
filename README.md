# Population Demographics Analysis System

A professional, real-world **Population Demographics Analysis Dashboard** built with Python and Streamlit. Upload any government-collected demographic CSV or Excel dataset and get instant, fully computed interactive analytics — no hardcoded sample results.

---

## Features

| # | Feature |
|---|---------|
| 1 | Upload demographic datasets in **CSV or Excel** format |
| 2 | Analyze population by **age groups** (0-17, 18-24, 25-34, …, 65+) |
| 3 | Display **male/female population distribution** with pie chart & pyramid |
| 4 | Analyze **income levels** (histogram, KDE, box plots by region) |
| 5 | Analyze **education levels** (horizontal bar, violin by income) |
| 6 | Display **employment statistics** (donut chart, heatmap, by-region bar) |
| 7 | Compare demographic information **across regions** |
| 8 | Identify **missing values** and **duplicate records** |
| 9 | **Interactive Plotly charts** and static Matplotlib/Seaborn graphs |
| 10 | **Statistical summaries** and auto-generated key insights |
| 11 | **Sidebar filters** for age, gender, income and region |
| 12 | **Download** analyzed results as CSV or Excel |

---

## Project Structure

```
Demographic_Analytics/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── utils/
    ├── __init__.py
    ├── data_processor.py       # Data loading, validation, cleaning, filtering
    ├── visualizations.py       # All chart and graph generation functions
    ├── components.py           # Reusable Streamlit UI components
    └── sample_data.py          # Synthetic dataset generator
```

---

## Prerequisites

- **Python 3.10 or later**  
- **pip** (Python package manager)

---

## Installation & Setup

### 1. Clone or download the project

```bash
# If you have git
git clone <repository-url>
cd Demographic_Analytics

# Or simply navigate to the project folder
cd path/to/Demographic_Analytics
```

### 2. (Recommended) Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `scipy` is required for KDE curves in the income histogram.  
> It is installed automatically as a dependency of `seaborn` / `statsmodels`, but if it is missing run:  
> `pip install scipy`

---

## Running the Application

```bash
streamlit run app.py
```

The app will open automatically in your default browser at **http://localhost:8501**.

---

## Using the Dashboard

### Option A — Upload Your Own Data

1. Click **Browse files** in the sidebar under *Data Source*.
2. Select a **CSV** (`.csv`) or **Excel** (`.xlsx` / `.xls`) file.
3. The system will auto-detect and normalise column names.

### Option B — Use the Built-in Sample Dataset

1. Click the **🎲 Use Sample Dataset** button in the sidebar.
2. A realistic synthetic dataset of 2 000 records is generated instantly.

---

## Expected Dataset Format

Your file must contain these columns (or any of the listed aliases):

| Canonical Name | Accepted Aliases | Type |
|----------------|------------------|------|
| `Age` | `age`, `age_years`, `age (years)` | Numeric |
| `Gender` | `sex`, `gender/sex` | Text (Male/Female/M/F) |
| `Income` | `salary`, `annual_income`, `household_income`, `income (usd)` | Numeric (USD) |
| `Education` | `education_level`, `educational_attainment` | Text |
| `Employment` | `employment_status`, `job_status`, `work_status` | Text |
| `Region` | `state`, `province`, `district`, `city`, `area`, `location`, `zone` | Text |

Column names are case-insensitive and whitespace-tolerant.

---

## Dashboard Tabs

| Tab | Contents |
|-----|----------|
| 🏠 **Overview** | KPI cards, gender pie, age bar, employment donut, education bar, key insights |
| ⚧ **Gender** | Gender breakdown table, gender-by-region stacked bar, population pyramid |
| 🎂 **Age** | Age group bar chart, statistics panel, age vs. income scatter with trend |
| 💰 **Income** | Histogram + KDE, box by region, violin by education, percentile table |
| 🎓 **Education** | Horizontal bar, education × employment heatmap |
| 💼 **Employment** | Donut chart, heatmap, employment rate by region |
| 🗺️ **Region** | Population + income dual-axis bar, gender-by-region, regional comparison table |
| 📋 **Data** | Descriptive statistics, data preview, CSV/Excel download |
| 🔍 **Quality** | Duplicate count, missing values by column, completeness %, raw vs. cleaned view |

---

## Generating a Standalone Sample CSV

```bash
python utils/sample_data.py          # generates sample_demographic_data.csv (2 000 rows)
python utils/sample_data.py 5000     # generate 5 000 rows
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: scipy` | Run `pip install scipy` |
| `ModuleNotFoundError: openpyxl` | Run `pip install openpyxl` |
| App does not open automatically | Navigate to `http://localhost:8501` in your browser |
| Columns not recognised | Rename columns to match the Expected Dataset Format table above |
| Empty charts after filtering | Relax the sidebar filters — the current combination matches 0 records |

---

## Technology Stack

| Library | Purpose |
|---------|---------|
| **Streamlit** | Web application framework |
| **Pandas** | Data loading, cleaning, transformation, aggregation |
| **NumPy** | Numerical operations and synthetic data generation |
| **Plotly** | Interactive charts (pie, bar, scatter, violin, box) |
| **Matplotlib** | Static charts (income KDE, population pyramid, heatmap) |
| **Seaborn** | Education × Employment heatmap |
| **OpenPyXL** | Excel file reading and writing |

---

## License

This project is provided for educational and analytical purposes.
