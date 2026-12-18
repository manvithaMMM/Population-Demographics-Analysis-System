"""
visualizations.py
-----------------
All chart and graph functions for the Population Demographics Analysis System.
Returns Plotly figures (interactive) or Matplotlib figures where appropriate.

Chart inventory:
  ORIGINAL (preserved):
    1.  plot_gender_pie
    2.  plot_age_group_bar
    3.  plot_income_distribution  (upgraded to histogram + bins)
    4.  plot_income_by_region
    5.  plot_education_distribution
    6.  plot_employment_distribution
    7.  plot_regional_comparison
    8.  plot_age_income_scatter
    9.  plot_education_employment_heatmap
    10. plot_income_by_education
    11. plot_gender_by_region
    12. plot_age_pyramid

  NEW:
    13. plot_income_histogram_bins
    14. plot_avg_income_by_age_group
    15. plot_median_income_by_age_group
    16. plot_income_boxplot_by_age_group
    17. plot_employment_rate_by_age_group
    18. plot_income_by_gender_bar
    19. plot_gender_employment_comparison
    20. plot_unemployment_reasons
    21. plot_income_vs_education_scatter
    22. plot_correlation_heatmap
    23. plot_income_frequency_bar
    24. plot_income_by_employment_bar
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.data_processor import (
    COL_AGE, COL_GENDER, COL_INCOME, COL_EDUCATION,
    COL_EMPLOYMENT, COL_REGION, COL_AGE_GROUP, AGE_LABELS,
)

# ---------------------------------------------------------------------------
# Shared style constants
# ---------------------------------------------------------------------------

PALETTE_GENDER  = {"Male": "#3b82f6", "Female": "#e879a0", "Other": "#a78bfa"}
ACCENT_COLOR    = "#3b82f6"
SECONDARY_COLOR = "#7c5cd8"
SUCCESS_COLOR   = "#22c55e"
WARNING_COLOR   = "#f59e0b"
DANGER_COLOR    = "#ef4444"
TEAL_COLOR      = "#0ea5e9"
ORANGE_COLOR    = "#f97316"

# Rich categorical palette (12 distinguishable colours)
CAT_PALETTE = [
    "#3b82f6", "#e879a0", "#10b981", "#f59e0b",
    "#7c5cd8", "#ef4444", "#0ea5e9", "#f97316",
    "#6366f1", "#14b8a6", "#84cc16", "#ec4899",
]

SEQUENTIAL_PALETTE = "Blues"
DIVERGING_PALETTE  = "RdYlBu"
PLOTLY_TEMPLATE    = "plotly_white"

LAYOUT_DEFAULTS = dict(
    paper_bgcolor="#ffffff",
    plot_bgcolor="#f0f4f8",
    font=dict(family="-apple-system, Segoe UI, sans-serif", size=13, color="#1f2328"),
    margin=dict(t=55, b=55, l=65, r=25),
    legend=dict(
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#e5e7eb",
        borderwidth=1,
        font=dict(size=12, color="#1f2328"),
    ),
)


def _apply_layout(fig: go.Figure, height: int = 420, **extra) -> go.Figure:
    fig.update_layout(height=height, **LAYOUT_DEFAULTS, **extra)
    fig.update_layout(
        title_font=dict(size=16, color="#1f2328"),
        xaxis=dict(tickfont=dict(size=12, color="#1f2328"), title_font=dict(size=13, color="#1f2328")),
        yaxis=dict(tickfont=dict(size=12, color="#1f2328"), title_font=dict(size=13, color="#1f2328")),
    )
    return fig


def _mpl_style():
    plt.rcParams.update({
        "figure.facecolor":  "#ffffff",
        "axes.facecolor":    "#f0f4f8",
        "axes.edgecolor":    "#cbd5e1",
        "axes.grid":         True,
        "grid.color":        "#e2e8f0",
        "grid.linestyle":    "--",
        "grid.alpha":        0.7,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "font.family":       "sans-serif",
        "axes.titlesize":    13,
        "axes.titlepad":     10,
        "axes.labelsize":    11,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "legend.fontsize":   10,
        "figure.dpi":        110,
    })


_mpl_style()


# ---------------------------------------------------------------------------
# Fallback helpers
# ---------------------------------------------------------------------------

def _empty_figure(message: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.text(0.5, 0.5, message, ha="center", va="center",
            fontsize=11, color="#57606a", transform=ax.transAxes)
    ax.axis("off")
    fig.set_facecolor("#ffffff")
    fig.tight_layout()
    return fig


def _empty_plotly(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=14, color="#57606a"),
    )
    _apply_layout(fig, height=300)
    fig.update_layout(xaxis_visible=False, yaxis_visible=False)
    return fig


# ===========================================================================
# ORIGINAL CHARTS (upgraded styling)
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Gender distribution — donut chart
# ---------------------------------------------------------------------------

def plot_gender_pie(gender_counts: pd.Series) -> go.Figure:
    labels  = gender_counts.index.tolist()
    values  = gender_counts.values.tolist()
    colors  = [PALETTE_GENDER.get(lbl, "#94a3b8") for lbl in labels]
    total   = sum(values)
    pcts    = [round(100 * v / max(total, 1), 1) for v in values]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.48,
        marker=dict(colors=colors, line=dict(color="#ffffff", width=2.5)),
        textinfo="label+percent",
        textfont=dict(size=12, color="#1f2328"),
        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
    ))
    _apply_layout(fig, height=370)
    fig.update_layout(
        title=dict(text="Gender Distribution", font=dict(size=14, color="#1f2328"), x=0.5),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


# ---------------------------------------------------------------------------
# 2. Age group bar chart
# ---------------------------------------------------------------------------

def plot_age_group_bar(age_group_counts: pd.Series) -> go.Figure:
    ordered = age_group_counts.reindex(
        [l for l in AGE_LABELS if l in age_group_counts.index], fill_value=0
    )
    if "Unknown" in age_group_counts.index and age_group_counts["Unknown"] > 0:
        ordered["Unknown"] = age_group_counts["Unknown"]

    total = ordered.sum()
    pcts  = [round(100 * v / max(total, 1), 1) for v in ordered.values]

    fig = go.Figure(go.Bar(
        x=ordered.index.tolist(),
        y=ordered.values.tolist(),
        marker_color=ACCENT_COLOR,
        marker_line=dict(color="#1d4ed8", width=1),
        hovertemplate="<b>%{x}</b><br>Population: %{y:,}<extra></extra>",
        text=[f"{v:,}<br>({p}%)" for v, p in zip(ordered.values, pcts)],
        textposition="outside",
        textfont=dict(size=10, color="#1f2328"),
    ))
    _apply_layout(fig, height=400)
    fig.update_layout(
        title=dict(text="Population by Age Group", font=dict(size=14), x=0.5),
        xaxis=dict(title="Age Group", tickfont=dict(size=11)),
        yaxis=dict(title="Population Count", gridcolor="#e2e8f0"),
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Income distribution histogram (upgraded — uses bins)
# ---------------------------------------------------------------------------

def plot_income_distribution(df: pd.DataFrame) -> plt.Figure:
    inc = df[COL_INCOME].dropna() if COL_INCOME in df.columns else pd.Series(dtype=float)
    if inc.empty:
        return _empty_figure("No income data available.")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.set_facecolor("#f0f4f8")

    if COL_GENDER in df.columns:
        genders = sorted(df[COL_GENDER].dropna().unique())
        for i, g in enumerate(genders):
            subset = df.loc[df[COL_GENDER] == g, COL_INCOME].dropna()
            color = PALETTE_GENDER.get(g, CAT_PALETTE[i % len(CAT_PALETTE)])
            ax.hist(subset, bins=30, alpha=0.55, color=color, label=g, density=False)
        ax.legend(title="Gender", framealpha=0.9)
    else:
        ax.hist(inc, bins=30, color=ACCENT_COLOR, alpha=0.75, density=False, edgecolor="#ffffff")
        ax.axvline(inc.median(), color=WARNING_COLOR, linewidth=1.8,
                   linestyle="--", label=f"Median: {inc.median():,.0f}")
        ax.axvline(inc.mean(),   color=DANGER_COLOR, linewidth=1.8,
                   linestyle=":",  label=f"Mean: {inc.mean():,.0f}")
        ax.legend(framealpha=0.9)

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_xlabel("Income", fontsize=11)
    ax.set_ylabel("Population Count", fontsize=12)
    ax.set_title("Income Distribution Level", fontsize=15, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Income by region — box plot
# ---------------------------------------------------------------------------

def plot_income_by_region(df: pd.DataFrame) -> go.Figure:
    if COL_REGION not in df.columns or COL_INCOME not in df.columns:
        return _empty_plotly("Income or Region data not available.")

    region_order = (
        df.groupby(COL_REGION)[COL_INCOME]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    colors_map = {r: CAT_PALETTE[i % len(CAT_PALETTE)] for i, r in enumerate(region_order)}

    fig = px.box(
        df.dropna(subset=[COL_INCOME, COL_REGION]),
        x=COL_REGION,
        y=COL_INCOME,
        category_orders={COL_REGION: region_order},
        color=COL_REGION,
        color_discrete_sequence=CAT_PALETTE,
        template=PLOTLY_TEMPLATE,
        labels={COL_INCOME: "Income", COL_REGION: "Region"},
        hover_data=[COL_AGE] if COL_AGE in df.columns else None,
    )
    _apply_layout(fig, height=440)
    fig.update_layout(
        title=dict(text="Income Distribution by Region", font=dict(size=14), x=0.5),
        showlegend=False,
        yaxis=dict(title="Income", tickformat=",", gridcolor="#e2e8f0"),
        xaxis=dict(title="Region"),
    )
    return fig


# ---------------------------------------------------------------------------
# 5. Education distribution — horizontal bar
# ---------------------------------------------------------------------------

def plot_education_distribution(edu_counts: pd.Series) -> go.Figure:
    if edu_counts.empty:
        return _empty_plotly("No education data available.")

    edu_sorted = edu_counts.sort_values(ascending=True)
    colors_list = [CAT_PALETTE[i % len(CAT_PALETTE)] for i in range(len(edu_sorted))]
    total = edu_sorted.sum()
    pcts  = [round(100 * v / max(total, 1), 1) for v in edu_sorted.values]

    fig = go.Figure(go.Bar(
        x=edu_sorted.values.tolist(),
        y=edu_sorted.index.tolist(),
        orientation="h",
        marker_color=colors_list,
        marker_line=dict(color="#ffffff", width=0.8),
        hovertemplate="<b>%{y}</b><br>Count: %{x:,}<extra></extra>",
        text=[f"{v:,} ({p}%)" for v, p in zip(edu_sorted.values, pcts)],
        textposition="outside",
        textfont=dict(size=10, color="#1f2328"),
    ))
    _apply_layout(fig, height=max(320, 55 * len(edu_sorted) + 100))
    fig.update_layout(
        title=dict(text="Education Level Distribution", font=dict(size=14), x=0.5),
        xaxis=dict(title="Number of People", gridcolor="#e2e8f0"),
        yaxis=dict(title="Education Level"),
    )
    return fig


# ---------------------------------------------------------------------------
# 6. Employment status — donut chart
# ---------------------------------------------------------------------------

def plot_employment_distribution(emp_counts: pd.Series) -> go.Figure:
    if emp_counts.empty:
        return _empty_plotly("No employment data available.")

    fig = go.Figure(go.Pie(
        labels=emp_counts.index.tolist(),
        values=emp_counts.values.tolist(),
        hole=0.42,
        marker=dict(
            colors=CAT_PALETTE[:len(emp_counts)],
            line=dict(color="#ffffff", width=2),
        ),
        textinfo="label+percent",
        textfont=dict(size=11, color="#1f2328"),
        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
    ))
    _apply_layout(fig, height=390)
    fig.update_layout(
        title=dict(text="Employment Status Distribution", font=dict(size=14), x=0.5),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


# ---------------------------------------------------------------------------
# 7. Regional comparison — dual-axis bar + line
# ---------------------------------------------------------------------------

def plot_regional_comparison(regional_df: pd.DataFrame) -> go.Figure:
    if regional_df.empty:
        return _empty_plotly("No regional data available.")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=regional_df["Region"],
            y=regional_df["Population"],
            name="Population",
            marker_color=ACCENT_COLOR,
            marker_line=dict(color="#1d4ed8", width=1),
            hovertemplate="<b>%{x}</b><br>Population: %{y:,}<extra></extra>",
        ),
        secondary_y=False,
    )
    if "Median Income" in regional_df.columns:
        fig.add_trace(
            go.Scatter(
                x=regional_df["Region"],
                y=regional_df["Median Income"],
                name="Median Income",
                mode="lines+markers",
                marker=dict(color=WARNING_COLOR, size=9, symbol="diamond"),
                line=dict(color=WARNING_COLOR, width=2.5),
                hovertemplate="<b>%{x}</b><br>Median Income: %{y:,.0f}<extra></extra>",
            ),
            secondary_y=True,
        )
    _apply_layout(fig, height=460)
    fig.update_layout(
        title=dict(text="Population & Median Income by Region", font=dict(size=14), x=0.5),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        barmode="group",
    )
    fig.update_yaxes(title_text="Population Count", secondary_y=False, gridcolor="#e2e8f0")
    fig.update_yaxes(title_text="Median Income", secondary_y=True,
                     tickformat=",", showgrid=False)
    fig.update_xaxes(title_text="Region")
    return fig


# ---------------------------------------------------------------------------
# 8. Age–income scatter
# ---------------------------------------------------------------------------

def plot_age_income_scatter(df: pd.DataFrame) -> go.Figure:
    subset = df.dropna(subset=[COL_AGE, COL_INCOME])
    if subset.empty:
        return _empty_plotly("Insufficient data for Age vs. Income scatter plot.")

    color_col = COL_GENDER if COL_GENDER in subset.columns else None
    if len(subset) > 5000:
        subset = subset.sample(5000, random_state=42)

    fig = px.scatter(
        subset,
        x=COL_AGE,
        y=COL_INCOME,
        color=color_col,
        color_discrete_map=PALETTE_GENDER if color_col else None,
        template=PLOTLY_TEMPLATE,
        opacity=0.5,
        labels={COL_AGE: "Age (years)", COL_INCOME: "Income"},
        hover_data=[COL_REGION] if COL_REGION in subset.columns else None,
        trendline="lowess",
    )
    _apply_layout(fig, height=440)
    fig.update_layout(
        title=dict(text="Age vs. Income (with LOWESS trend)", font=dict(size=14), x=0.5),
        yaxis=dict(tickformat=",", gridcolor="#e2e8f0"),
        xaxis=dict(title="Age (years)"),
    )
    return fig


# ---------------------------------------------------------------------------
# 9. Education × employment heatmap (Matplotlib)
# ---------------------------------------------------------------------------

def plot_education_employment_heatmap(df: pd.DataFrame) -> plt.Figure:
    if COL_EDUCATION not in df.columns or COL_EMPLOYMENT not in df.columns:
        return _empty_figure("Education or Employment data not available.")

    ct = pd.crosstab(df[COL_EDUCATION], df[COL_EMPLOYMENT])
    if ct.empty:
        return _empty_figure("No data to display.")

    ct = ct.iloc[:10, :8]
    fig, ax = plt.subplots(figsize=(max(9, ct.shape[1] * 1.5), max(5, ct.shape[0] * 0.75)))
    ax.set_facecolor("#f0f4f8")
    sns.heatmap(
        ct, annot=True, fmt="d",
        cmap="Blues",
        linewidths=0.5, linecolor="#e2e8f0",
        ax=ax,
        cbar_kws={"label": "Count", "shrink": 0.8},
        annot_kws={"size": 10, "color": "#1f2328"},
    )
    ax.set_xlabel("Employment Status", fontsize=11, labelpad=8)
    ax.set_ylabel("Education Level", fontsize=11, labelpad=8)
    ax.set_title("Education Level × Employment Status", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 10. Income by education — violin + box
# ---------------------------------------------------------------------------

def plot_income_by_education(df: pd.DataFrame) -> go.Figure:
    if COL_EDUCATION not in df.columns or COL_INCOME not in df.columns:
        return _empty_plotly("Education or Income data not available.")

    subset = df.dropna(subset=[COL_EDUCATION, COL_INCOME])
    if subset.empty:
        return _empty_plotly("No data available.")

    edu_order = (
        subset.groupby(COL_EDUCATION)[COL_INCOME]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    fig = px.violin(
        subset,
        x=COL_EDUCATION,
        y=COL_INCOME,
        category_orders={COL_EDUCATION: edu_order},
        box=True,
        template=PLOTLY_TEMPLATE,
        color=COL_EDUCATION,
        color_discrete_sequence=CAT_PALETTE,
        labels={COL_INCOME: "Income", COL_EDUCATION: "Education Level"},
    )
    _apply_layout(fig, height=460)
    fig.update_layout(
        title=dict(text="Income Distribution by Education Level", font=dict(size=14), x=0.5),
        showlegend=False,
        yaxis=dict(tickformat=",", gridcolor="#e2e8f0"),
        xaxis=dict(tickangle=-25),
    )
    return fig


# ---------------------------------------------------------------------------
# 11. Gender breakdown per region — stacked bar
# ---------------------------------------------------------------------------

def plot_gender_by_region(df: pd.DataFrame) -> go.Figure:
    if COL_REGION not in df.columns or COL_GENDER not in df.columns:
        return _empty_plotly("Region or Gender data not available.")

    ct = pd.crosstab(df[COL_REGION], df[COL_GENDER])
    if ct.empty:
        return _empty_plotly("No data available.")

    region_order = ct.sum(axis=1).sort_values(ascending=False).index.tolist()
    ct = ct.reindex(region_order)

    fig = go.Figure()
    for gender in ct.columns:
        fig.add_trace(go.Bar(
            name=gender,
            x=ct.index.tolist(),
            y=ct[gender].tolist(),
            marker_color=PALETTE_GENDER.get(gender, "#94a3b8"),
            hovertemplate=f"<b>%{{x}}</b><br>{gender}: %{{y:,}}<extra></extra>",
        ))
    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Gender Distribution by Region", font=dict(size=14), x=0.5),
        barmode="stack",
        xaxis=dict(title="Region"),
        yaxis=dict(title="Population", gridcolor="#e2e8f0"),
        legend_title="Gender",
    )
    return fig


# ---------------------------------------------------------------------------
# 12. Population pyramid (Matplotlib)
# ---------------------------------------------------------------------------

def plot_age_pyramid(df: pd.DataFrame) -> plt.Figure:
    if COL_AGE_GROUP not in df.columns or COL_GENDER not in df.columns:
        return _empty_figure("Age Group or Gender data not available.")

    groups = [l for l in AGE_LABELS if l in df[COL_AGE_GROUP].values]
    if not groups:
        return _empty_figure("No age group data to display.")

    male_counts   = []
    female_counts = []
    for grp in groups:
        sub = df[df[COL_AGE_GROUP] == grp]
        male_counts.append(int((sub[COL_GENDER] == "Male").sum()))
        female_counts.append(int((sub[COL_GENDER] == "Female").sum()))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_facecolor("#f0f4f8")
    y = np.arange(len(groups))
    ax.barh(y, [-v for v in male_counts],   color=PALETTE_GENDER["Male"],
            alpha=0.85, label="Male",   edgecolor="#ffffff")
    ax.barh(y, female_counts, color=PALETTE_GENDER["Female"],
            alpha=0.85, label="Female", edgecolor="#ffffff")
    ax.set_yticks(y)
    ax.set_yticklabels(groups, fontsize=10)
    ax.set_xlabel("Population Count", fontsize=11)
    ax.set_title("Population Pyramid by Age Group & Gender",
                 fontsize=13, fontweight="bold", pad=10)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{abs(x):,.0f}"))
    ax.axvline(0, color="#6b7280", linewidth=0.8)
    ax.legend(loc="lower right", framealpha=0.9)
    fig.tight_layout()
    return fig


# ===========================================================================
# NEW CHARTS
# ===========================================================================

# ---------------------------------------------------------------------------
# 13. Income histogram with configurable bins (Plotly)
# ---------------------------------------------------------------------------

def plot_income_histogram_bins(df: pd.DataFrame, bin_edges: list | None = None) -> go.Figure:
    """
    Plotly histogram of income with optional custom bin edges.
    Shows count (not normalized frequency), with median and mean lines.
    """
    if COL_INCOME not in df.columns:
        return _empty_plotly("Income data not available.")

    inc = df[COL_INCOME].dropna()
    if inc.empty:
        return _empty_plotly("Income column contains no valid values.")

    kwargs = {}
    if bin_edges and len(bin_edges) >= 2:
        kwargs["xbins"] = dict(start=bin_edges[0], end=bin_edges[-1],
                               size=bin_edges[1] - bin_edges[0])

    fig = go.Figure(go.Histogram(
        x=inc,
        marker_color=ACCENT_COLOR,
        marker_line=dict(color="#1d4ed8", width=0.8),
        opacity=0.82,
        hovertemplate="Income range: %{x}<br>Count: %{y:,}<extra></extra>",
        **kwargs,
    ))

    median_inc = float(inc.median())
    mean_inc   = float(inc.mean())

    fig.add_vline(x=median_inc, line_dash="dash", line_color=WARNING_COLOR, line_width=2.2,
                  annotation=dict(text=f"Median: {median_inc:,.0f}", showarrow=False,
                                  font=dict(color=WARNING_COLOR, size=11),
                                  yref="paper", y=0.95))
    fig.add_vline(x=mean_inc, line_dash="dot", line_color=DANGER_COLOR, line_width=2.2,
                  annotation=dict(text=f"Mean: {mean_inc:,.0f}", showarrow=False,
                                  font=dict(color=DANGER_COLOR, size=11),
                                  yref="paper", y=0.86))

    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Income Distribution Level Histogram", font=dict(size=16), x=0.5),
        xaxis=dict(title="Income", tickformat=",", gridcolor="#e2e8f0"),
        yaxis=dict(title="Number of People", gridcolor="#e2e8f0"),
        bargap=0.04,
    )
    return fig


# ---------------------------------------------------------------------------
# 14. Average income by age group (bar)
# ---------------------------------------------------------------------------

def plot_avg_income_by_age_group(age_income_df: pd.DataFrame) -> go.Figure:
    """
    Bar chart of average (mean) income per age group.
    age_income_df: output of income_stats_by_group(df, COL_AGE_GROUP)
    """
    if age_income_df.empty:
        return _empty_plotly("Age group income data not available.")

    # Reorder by AGE_LABELS where possible
    present = [l for l in AGE_LABELS if l in age_income_df["Group"].values]
    others  = [g for g in age_income_df["Group"].values if g not in present]
    ordered = age_income_df.set_index("Group").reindex(present + others).reset_index()
    ordered = ordered.dropna(subset=["Mean Income"])

    top_group = ordered.loc[ordered["Mean Income"].idxmax(), "Group"] if not ordered.empty else None

    colors = [
        "#ef4444" if row["Group"] == top_group else ACCENT_COLOR
        for _, row in ordered.iterrows()
    ]

    fig = go.Figure(go.Bar(
        x=ordered["Group"].tolist(),
        y=ordered["Mean Income"].tolist(),
        marker_color=colors,
        marker_line=dict(color="#1d4ed8", width=0.8),
        text=[f"{v:,.0f}" for v in ordered["Mean Income"]],
        textposition="outside",
        textfont=dict(size=10, color="#1f2328"),
        hovertemplate="<b>%{x}</b><br>Mean Income: %{y:,.0f}<br>n=%{customdata:,}<extra></extra>",
        customdata=ordered["Count"].tolist(),
    ))

    if top_group:
        top_val = float(ordered.loc[ordered["Group"] == top_group, "Mean Income"].iloc[0])
        fig.add_annotation(
            x=top_group, y=top_val,
            text=f"⭐ Highest",
            showarrow=True, arrowhead=2, arrowcolor="#ef4444",
            font=dict(size=11, color="#ef4444"),
            yshift=18,
        )

    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Average Income by Age Group", font=dict(size=14), x=0.5),
        xaxis=dict(title="Age Group"),
        yaxis=dict(title="Mean Income", tickformat=",", gridcolor="#e2e8f0"),
    )
    return fig


# ---------------------------------------------------------------------------
# 15. Median income by age group (bar)
# ---------------------------------------------------------------------------

def plot_median_income_by_age_group(age_income_df: pd.DataFrame) -> go.Figure:
    if age_income_df.empty:
        return _empty_plotly("Age group income data not available.")

    present = [l for l in AGE_LABELS if l in age_income_df["Group"].values]
    others  = [g for g in age_income_df["Group"].values if g not in present]
    ordered = age_income_df.set_index("Group").reindex(present + others).reset_index()
    ordered = ordered.dropna(subset=["Median Income"])

    top_group = ordered.loc[ordered["Median Income"].idxmax(), "Group"] if not ordered.empty else None
    colors = [
        "#7c5cd8" if row["Group"] == top_group else TEAL_COLOR
        for _, row in ordered.iterrows()
    ]

    fig = go.Figure(go.Bar(
        x=ordered["Group"].tolist(),
        y=ordered["Median Income"].tolist(),
        marker_color=colors,
        marker_line=dict(color="#0369a1", width=0.8),
        text=[f"{v:,.0f}" for v in ordered["Median Income"]],
        textposition="outside",
        textfont=dict(size=10, color="#1f2328"),
        hovertemplate="<b>%{x}</b><br>Median Income: %{y:,.0f}<br>n=%{customdata:,}<extra></extra>",
        customdata=ordered["Count"].tolist(),
    ))
    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Median Income by Age Group", font=dict(size=14), x=0.5),
        xaxis=dict(title="Age Group"),
        yaxis=dict(title="Median Income", tickformat=",", gridcolor="#e2e8f0"),
    )
    return fig


# ---------------------------------------------------------------------------
# 16. Income box plot by age group
# ---------------------------------------------------------------------------

def plot_income_boxplot_by_age_group(df: pd.DataFrame) -> go.Figure:
    if COL_AGE_GROUP not in df.columns or COL_INCOME not in df.columns:
        return _empty_plotly("Age group or Income data not available.")

    subset = df.dropna(subset=[COL_AGE_GROUP, COL_INCOME])
    present = [l for l in AGE_LABELS if l in subset[COL_AGE_GROUP].values]

    fig = go.Figure()
    for i, grp in enumerate(present):
        grp_data = subset.loc[subset[COL_AGE_GROUP] == grp, COL_INCOME]
        fig.add_trace(go.Box(
            y=grp_data.tolist(),
            name=grp,
            marker_color=CAT_PALETTE[i % len(CAT_PALETTE)],
            boxmean=True,
            hovertemplate=(
                f"<b>{grp}</b><br>"
                "Min: %{customdata[0]:,.0f}<br>"
                "Q1: %{customdata[1]:,.0f}<br>"
                "Median: %{customdata[2]:,.0f}<br>"
                "Q3: %{customdata[3]:,.0f}<br>"
                "Max: %{customdata[4]:,.0f}<extra></extra>"
            ),
            customdata=[[
                grp_data.min(), grp_data.quantile(0.25),
                grp_data.median(), grp_data.quantile(0.75), grp_data.max(),
            ]] * len(grp_data),
        ))
    _apply_layout(fig, height=460)
    fig.update_layout(
        title=dict(text="Income Box Plot by Age Group", font=dict(size=14), x=0.5),
        xaxis=dict(title="Age Group"),
        yaxis=dict(title="Income", tickformat=",", gridcolor="#e2e8f0"),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# 17. Employment rate by age group (bar)
# ---------------------------------------------------------------------------

def plot_employment_rate_by_age_group(employment_by_age: pd.DataFrame) -> go.Figure:
    """
    employment_by_age: DataFrame with columns
      Age Group, Count, Employment Rate %, Unemployment Rate %
    """
    if employment_by_age.empty:
        return _empty_plotly("Employment by age group data not available.")

    df_plot = employment_by_age.dropna(subset=["Employment Rate %"])

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Employment Rate %",
        x=df_plot["Age Group"].tolist(),
        y=df_plot["Employment Rate %"].tolist(),
        marker_color=SUCCESS_COLOR,
        marker_line=dict(color="#15803d", width=0.8),
        text=[f"{v}%" for v in df_plot["Employment Rate %"]],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Employment: %{y:.1f}%<extra></extra>",
    ))
    if "Unemployment Rate %" in df_plot.columns:
        fig.add_trace(go.Bar(
            name="Unemployment Rate %",
            x=df_plot["Age Group"].tolist(),
            y=df_plot["Unemployment Rate %"].tolist(),
            marker_color=DANGER_COLOR,
            marker_line=dict(color="#991b1b", width=0.8),
            text=[f"{v}%" for v in df_plot["Unemployment Rate %"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Unemployment: %{y:.1f}%<extra></extra>",
        ))
    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Employment & Unemployment Rate by Age Group", font=dict(size=14), x=0.5),
        barmode="group",
        xaxis=dict(title="Age Group"),
        yaxis=dict(title="Rate (%)", gridcolor="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# 18. Income by gender — grouped bar (mean + median)
# ---------------------------------------------------------------------------

def plot_income_by_gender_bar(gender_income_df: pd.DataFrame) -> go.Figure:
    if gender_income_df.empty:
        return _empty_plotly("Gender income data not available.")

    genders = gender_income_df["Group"].tolist()
    means   = gender_income_df["Mean Income"].tolist()
    medians = gender_income_df["Median Income"].tolist()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Mean Income",
        x=genders,
        y=means,
        marker_color=ACCENT_COLOR,
        text=[f"{v:,.0f}" for v in means],
        textposition="outside",
        textfont=dict(size=11),
        hovertemplate="<b>%{x}</b><br>Mean Income: %{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="Median Income",
        x=genders,
        y=medians,
        marker_color=TEAL_COLOR,
        text=[f"{v:,.0f}" for v in medians],
        textposition="outside",
        textfont=dict(size=11),
        hovertemplate="<b>%{x}</b><br>Median Income: %{y:,.0f}<extra></extra>",
    ))
    _apply_layout(fig, height=420)
    fig.update_layout(
        title=dict(text="Income Comparison by Gender (Mean vs Median)", font=dict(size=14), x=0.5),
        barmode="group",
        xaxis=dict(title="Gender"),
        yaxis=dict(title="Income", tickformat=",", gridcolor="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# 19. Gender employment comparison — grouped bar
# ---------------------------------------------------------------------------

def plot_gender_employment_comparison(df: pd.DataFrame) -> go.Figure:
    if COL_GENDER not in df.columns or COL_EMPLOYMENT not in df.columns:
        return _empty_plotly("Gender or Employment data not available.")

    ct = pd.crosstab(df[COL_GENDER], df[COL_EMPLOYMENT], normalize="index").mul(100).round(1)
    if ct.empty:
        return _empty_plotly("No data available.")

    fig = go.Figure()
    for i, status in enumerate(ct.columns):
        fig.add_trace(go.Bar(
            name=status,
            x=ct.index.tolist(),
            y=ct[status].tolist(),
            marker_color=CAT_PALETTE[i % len(CAT_PALETTE)],
            text=[f"{v:.1f}%" for v in ct[status]],
            textposition="inside",
            textfont=dict(size=10, color="#ffffff"),
            hovertemplate=f"<b>%{{x}}</b><br>{status}: %{{y:.1f}}%<extra></extra>",
        ))
    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Employment Status by Gender (%)", font=dict(size=14), x=0.5),
        barmode="stack",
        xaxis=dict(title="Gender"),
        yaxis=dict(title="Percentage (%)", gridcolor="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return fig


# ---------------------------------------------------------------------------
# 20. Unemployment reasons bar chart
# ---------------------------------------------------------------------------

def plot_unemployment_reasons(reasons_series: pd.Series) -> go.Figure:
    if reasons_series is None or reasons_series.empty:
        return _empty_plotly("No unemployment reason data available.")

    total = reasons_series.sum()
    pcts  = (reasons_series / max(total, 1) * 100).round(1)
    top_reason = reasons_series.idxmax()

    colors = [
        "#ef4444" if r == top_reason else CAT_PALETTE[i % len(CAT_PALETTE)]
        for i, r in enumerate(reasons_series.index)
    ]

    fig = go.Figure(go.Bar(
        x=reasons_series.index.tolist(),
        y=reasons_series.values.tolist(),
        marker_color=colors,
        text=[f"{c:,} ({p}%)" for c, p in zip(reasons_series.values, pcts)],
        textposition="outside",
        textfont=dict(size=10, color="#1f2328"),
        hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>",
    ))
    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Unemployment Reasons", font=dict(size=14), x=0.5),
        xaxis=dict(title="Reason", tickangle=-20),
        yaxis=dict(title="Number of Unemployed", gridcolor="#e2e8f0"),
    )
    return fig


# ---------------------------------------------------------------------------
# 21. Income vs education scatter
# ---------------------------------------------------------------------------

def plot_income_vs_education_scatter(df: pd.DataFrame) -> go.Figure:
    if COL_EDUCATION not in df.columns or COL_INCOME not in df.columns:
        return _empty_plotly("Education or Income data not available.")

    subset = df.dropna(subset=[COL_EDUCATION, COL_INCOME])
    if len(subset) > 5000:
        subset = subset.sample(5000, random_state=99)

    edu_order = (
        subset.groupby(COL_EDUCATION)[COL_INCOME]
        .median()
        .sort_values()
        .index.tolist()
    )
    color_map = {edu: CAT_PALETTE[i % len(CAT_PALETTE)] for i, edu in enumerate(edu_order)}

    fig = px.strip(
        subset,
        x=COL_EDUCATION,
        y=COL_INCOME,
        color=COL_EDUCATION,
        category_orders={COL_EDUCATION: edu_order},
        color_discrete_map=color_map,
        template=PLOTLY_TEMPLATE,
        labels={COL_INCOME: "Income", COL_EDUCATION: "Education Level"},
    )
    _apply_layout(fig, height=450)
    fig.update_layout(
        title=dict(text="Income vs. Education Level (Strip Chart)", font=dict(size=14), x=0.5),
        showlegend=False,
        yaxis=dict(tickformat=",", gridcolor="#e2e8f0"),
        xaxis=dict(tickangle=-20),
    )
    return fig


# ---------------------------------------------------------------------------
# 22. Correlation heatmap (Matplotlib)
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    numeric_df = df.select_dtypes(include="number").dropna(axis=1, how="all")
    if numeric_df.shape[1] < 2:
        return _empty_figure("Insufficient numeric columns for correlation analysis.")

    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(max(6, len(corr) * 1.1), max(5, len(corr) * 1.0)))
    ax.set_facecolor("#f0f4f8")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu",
        center=0,
        linewidths=0.5,
        linecolor="#e2e8f0",
        cbar_kws={"label": "Correlation", "shrink": 0.8},
        annot_kws={"size": 10},
        vmin=-1,
        vmax=1,
    )
    ax.set_title("Correlation Heatmap (Numeric Variables)",
                 fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 23. Income frequency bar (Plotly)
# ---------------------------------------------------------------------------

def plot_income_frequency_bar(freq_df: pd.DataFrame) -> go.Figure:
    """
    Bar chart from compute_income_bins() result.
    freq_df columns: Income Range, Count, Percentage (%)
    """
    if freq_df.empty:
        return _empty_plotly("Income frequency data not available.")

    top_range = freq_df.loc[freq_df["Count"].idxmax(), "Income Range"] if not freq_df.empty else None
    colors = [
        "#ef4444" if row["Income Range"] == top_range else ACCENT_COLOR
        for _, row in freq_df.iterrows()
    ]

    fig = go.Figure(go.Bar(
        x=freq_df["Income Range"].tolist(),
        y=freq_df["Count"].tolist(),
        marker_color=colors,
        marker_line=dict(color="#1d4ed8", width=0.8),
        text=[f"{c:,} ({p}%)" for c, p in zip(freq_df["Count"], freq_df["Percentage (%)"])],
        textposition="outside",
        textfont=dict(size=10, color="#1f2328"),
        hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>",
    ))
    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Income Frequency Distribution", font=dict(size=16), x=0.5),
        xaxis=dict(title="Income Range", tickangle=-20),
        yaxis=dict(title="Number of People", gridcolor="#e2e8f0"),
    )
    return fig


# ---------------------------------------------------------------------------
# 24. Income by employment status — bar
# ---------------------------------------------------------------------------

def plot_income_by_employment_bar(emp_income_df: pd.DataFrame) -> go.Figure:
    if emp_income_df.empty:
        return _empty_plotly("Employment income data not available.")

    df_plot = emp_income_df.sort_values("Median Income", ascending=False)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Mean Income",
        x=df_plot["Group"].tolist(),
        y=df_plot["Mean Income"].tolist(),
        marker_color=ACCENT_COLOR,
        text=[f"{v:,.0f}" for v in df_plot["Mean Income"]],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Mean: %{y:,.0f}<br>n=%{customdata:,}<extra></extra>",
        customdata=df_plot["Count"].tolist(),
    ))
    fig.add_trace(go.Bar(
        name="Median Income",
        x=df_plot["Group"].tolist(),
        y=df_plot["Median Income"].tolist(),
        marker_color=SUCCESS_COLOR,
        text=[f"{v:,.0f}" for v in df_plot["Median Income"]],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Median: %{y:,.0f}<extra></extra>",
    ))
    _apply_layout(fig, height=440)
    fig.update_layout(
        title=dict(text="Income by Employment Status", font=dict(size=14), x=0.5),
        barmode="group",
        xaxis=dict(title="Employment Status", tickangle=-20),
        yaxis=dict(title="Income", tickformat=",", gridcolor="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
    )
    return fig


# ===========================================================================
# DATA STORY VISUAL FINDINGS
# ===========================================================================

def plot_story_age_group_distribution(df: pd.DataFrame) -> go.Figure:
    if COL_AGE_GROUP not in df.columns:
        return _empty_plotly("Age group data is not available.")
    counts = df[COL_AGE_GROUP].dropna().astype(str).value_counts()
    counts = counts[counts.index != "Unknown"].sort_values(ascending=False)
    if counts.empty:
        return _empty_plotly("Age group data is not available.")
    pcts = counts.div(counts.sum()).mul(100).round(1)
    colors = ["#ef4444" if i == counts.idxmax() else "#3b82f6" for i in counts.index]
    fig = go.Figure(go.Bar(
        x=counts.index.tolist(),
        y=counts.values.tolist(),
        marker_color=colors,
        text=[f"{v:,} ({pct:.1f}%)" for v, pct in zip(counts.values, pcts.values)],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Population: %{y:,}<extra></extra>",
    ))
    _apply_layout(fig, height=420)
    fig.update_layout(
        title=dict(text="Age Group Distribution", font=dict(size=16), x=0.5),
        xaxis=dict(title="Age Group", tickangle=-20),
        yaxis=dict(title="Population Count", gridcolor="#e2e8f0"),
    )
    return fig


def plot_story_gender_distribution(df: pd.DataFrame) -> go.Figure:
    if COL_GENDER not in df.columns:
        return _empty_plotly("Gender data is not available.")
    counts = df[COL_GENDER].dropna().value_counts()
    if counts.empty:
        return _empty_plotly("Gender data is not available.")
    fig = go.Figure(go.Pie(
        labels=counts.index.tolist(),
        values=counts.values.tolist(),
        hole=0.42,
        marker=dict(colors=[PALETTE_GENDER.get(str(x), "#94a3b8") for x in counts.index],
                    line=dict(color="#ffffff", width=2)),
        textinfo="label+percent",
        textfont=dict(size=12, color="#1f2328"),
        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
    ))
    _apply_layout(fig, height=420)
    fig.update_layout(
        title=dict(text="Gender Distribution", font=dict(size=16), x=0.5),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


def plot_story_income_distribution(df: pd.DataFrame) -> go.Figure:
    if COL_INCOME not in df.columns:
        return _empty_plotly("Income data is not available.")
    income = pd.to_numeric(df[COL_INCOME], errors="coerce").dropna()
    if income.empty:
        return _empty_plotly("Income column contains no valid values.")
    fig = go.Figure(go.Histogram(
        x=income,
        nbinsx=min(20, max(8, int(np.sqrt(len(income))))),
        marker_color=ACCENT_COLOR,
        marker_line=dict(color="#1d4ed8", width=0.8),
        hovertemplate="Income range: %{x}<br>Population: %{y:,}<extra></extra>",
    ))
    median = float(income.median())
    mean = float(income.mean())
    fig.add_vline(x=median, line_dash="dash", line_color=WARNING_COLOR, line_width=2,
                  annotation=dict(text=f"Median {median:,.0f}", y=0.95, yref="paper",
                                  font=dict(size=11, color="#78350f")))
    fig.add_vline(x=mean, line_dash="dot", line_color=DANGER_COLOR, line_width=2,
                  annotation=dict(text=f"Mean {mean:,.0f}", y=0.86, yref="paper",
                                  font=dict(size=11, color="#991b1b")))
    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Income Distribution", font=dict(size=16), x=0.5),
        xaxis=dict(title="Income", tickformat=","),
        yaxis=dict(title="Population Count", gridcolor="#e2e8f0"),
        bargap=0.04,
    )
    return fig


def plot_story_income_measures(df: pd.DataFrame) -> go.Figure:
    if COL_INCOME not in df.columns:
        return _empty_plotly("Income data is not available.")
    income = pd.to_numeric(df[COL_INCOME], errors="coerce").dropna()
    if income.empty:
        return _empty_plotly("Income column contains no valid values.")
    positive = income[income > 0]
    mode_value = float(positive.mode().iloc[0]) if not positive.empty and not positive.mode().empty else None
    measures = {
        "Mean": float(income.mean()),
        "Median": float(income.median()),
        "Mode": mode_value,
    }
    labels = [key for key, value in measures.items() if value is not None]
    values = [measures[key] for key in labels]
    colors = ["#ef4444" if key == "Mean" else "#f59e0b" if key == "Median" else "#10b981" for key in labels]
    fig = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=colors,
        text=[f"{value:,.0f}" for value in values],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Income: %{y:,.0f}<extra></extra>",
    ))
    _apply_layout(fig, height=390)
    fig.update_layout(
        title=dict(text="Mean, Median and Mode of Income", font=dict(size=16), x=0.5),
        xaxis=dict(title="Income Measure"),
        yaxis=dict(title="Income", tickformat=",", gridcolor="#e2e8f0"),
    )
    return fig


def plot_story_income_by_age_group(df: pd.DataFrame) -> go.Figure:
    if COL_AGE_GROUP not in df.columns or COL_INCOME not in df.columns:
        return _empty_plotly("Age group or income data is not available.")
    group = df.dropna(subset=[COL_AGE_GROUP, COL_INCOME]).copy()
    group[COL_INCOME] = pd.to_numeric(group[COL_INCOME], errors="coerce")
    group = group.dropna(subset=[COL_INCOME])
    if group.empty:
        return _empty_plotly("Age group income data is not available.")
    summary = group.groupby(COL_AGE_GROUP)[COL_INCOME].median().sort_values(ascending=False)
    if summary.empty:
        return _empty_plotly("Age group income data is not available.")
    colors = ["#ef4444" if value == summary.max() else "#3b82f6" for value in summary.values]
    fig = go.Figure(go.Bar(
        x=summary.index.tolist(),
        y=summary.values.tolist(),
        marker_color=colors,
        text=[f"{value:,.0f}" for value in summary.values],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Median income: %{y:,.0f}<extra></extra>",
    ))
    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Income by Age Group", font=dict(size=16), x=0.5),
        xaxis=dict(title="Age Group", tickangle=-20),
        yaxis=dict(title="Median Income", tickformat=",", gridcolor="#e2e8f0"),
    )
    return fig


def plot_story_income_by_gender(df: pd.DataFrame) -> go.Figure:
    if COL_GENDER not in df.columns or COL_INCOME not in df.columns:
        return _empty_plotly("Gender or income data is not available.")
    group = df.dropna(subset=[COL_GENDER, COL_INCOME]).copy()
    group[COL_INCOME] = pd.to_numeric(group[COL_INCOME], errors="coerce")
    group = group.dropna(subset=[COL_INCOME])
    if group.empty:
        return _empty_plotly("Gender income data is not available.")
    summary = group.groupby(COL_GENDER)[COL_INCOME].median().sort_values(ascending=False)
    colors = ["#ef4444" if value == summary.max() else "#10b981" for value in summary.values]
    fig = go.Figure(go.Bar(
        x=summary.index.tolist(),
        y=summary.values.tolist(),
        marker_color=colors,
        text=[f"{value:,.0f}" for value in summary.values],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Median income: %{y:,.0f}<extra></extra>",
    ))
    _apply_layout(fig, height=410)
    fig.update_layout(
        title=dict(text="Income by Gender", font=dict(size=16), x=0.5),
        xaxis=dict(title="Gender"),
        yaxis=dict(title="Median Income", tickformat=",", gridcolor="#e2e8f0"),
    )
    return fig


def plot_story_education_distribution(df: pd.DataFrame) -> go.Figure:
    if COL_EDUCATION not in df.columns:
        return _empty_plotly("Education data is not available.")
    counts = df[COL_EDUCATION].dropna().value_counts().sort_values(ascending=True)
    if counts.empty:
        return _empty_plotly("Education data is not available.")
    total = counts.sum()
    fig = go.Figure(go.Bar(
        y=counts.index.tolist(),
        x=counts.values.tolist(),
        orientation="h",
        marker_color=ACCENT_COLOR,
        text=[f"{value:,} ({100*value/total:.1f}%)" for value in counts.values],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Population: %{x:,}<extra></extra>",
    ))
    _apply_layout(fig, height=max(380, 60 * len(counts)))
    fig.update_layout(
        title=dict(text="Education Level Distribution", font=dict(size=16), x=0.5),
        xaxis=dict(title="Population Count", gridcolor="#e2e8f0"),
        yaxis=dict(title="Education Level"),
    )
    return fig


def plot_story_employment_distribution(df: pd.DataFrame) -> go.Figure:
    if COL_EMPLOYMENT not in df.columns:
        return _empty_plotly("Employment data is not available.")
    counts = df[COL_EMPLOYMENT].dropna().value_counts()
    if counts.empty:
        return _empty_plotly("Employment data is not available.")
    fig = go.Figure(go.Pie(
        labels=counts.index.tolist(),
        values=counts.values.tolist(),
        hole=0.42,
        marker=dict(colors=CAT_PALETTE[:len(counts)], line=dict(color="#ffffff", width=2)),
        textinfo="label+percent",
        textfont=dict(size=12, color="#1f2328"),
        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
    ))
    _apply_layout(fig, height=420)
    fig.update_layout(
        title=dict(text="Employment Status Distribution", font=dict(size=16), x=0.5),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


def plot_story_employment_by_education(df: pd.DataFrame) -> go.Figure:
    if COL_EDUCATION not in df.columns or COL_EMPLOYMENT not in df.columns:
        return _empty_plotly("Education or employment data is not available.")
    crosstab = pd.crosstab(
        df[COL_EDUCATION].dropna(),
        df[COL_EMPLOYMENT].dropna(),
    )
    if crosstab.empty:
        return _empty_plotly("Education and employment data is not available.")
    crosstab = crosstab.loc[crosstab.sum(axis=1).sort_values(ascending=False).index]
    fig = go.Figure()
    for i, status in enumerate(crosstab.columns):
        fig.add_trace(go.Bar(
            name=str(status),
            x=crosstab.index.tolist(),
            y=crosstab[status].tolist(),
            marker_color=CAT_PALETTE[i % len(CAT_PALETTE)],
            text=[str(value) for value in crosstab[status].tolist()],
            textposition="inside",
            textfont=dict(size=10, color="#ffffff"),
            hovertemplate=f"<b>%{{x}}</b><br>{status}: %{{y:,}}<extra></extra>",
        ))
    _apply_layout(fig, height=460)
    fig.update_layout(
        title=dict(text="Employment Status by Education Level", font=dict(size=16), x=0.5),
        barmode="stack",
        xaxis=dict(title="Education Level", tickangle=-20),
        yaxis=dict(title="Population Count", gridcolor="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return fig


def plot_story_regional_distribution(df: pd.DataFrame) -> go.Figure:
    if COL_REGION not in df.columns:
        return _empty_plotly("Regional data is not available.")
    counts = df[COL_REGION].dropna().value_counts().sort_values(ascending=False)
    if counts.empty:
        return _empty_plotly("Regional data is not available.")
    total = counts.sum()
    fig = go.Figure(go.Bar(
        x=counts.index.tolist(),
        y=counts.values.tolist(),
        marker_color=["#ef4444" if i == counts.idxmax() else ACCENT_COLOR for i in counts.index],
        text=[f"{value:,} ({100*value/total:.1f}%)" for value in counts.values],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Population: %{y:,}<extra></extra>",
    ))
    _apply_layout(fig, height=430)
    fig.update_layout(
        title=dict(text="Regional Distribution", font=dict(size=16), x=0.5),
        xaxis=dict(title="Region", tickangle=-20),
        yaxis=dict(title="Population Count", gridcolor="#e2e8f0"),
    )
    return fig
