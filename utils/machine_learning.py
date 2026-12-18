"""
machine_learning.py
-------------------
Complete Machine Learning Lab for the Population Demographics Analysis System.

Provides:
  - Feature / target validation
  - Train-test splitting (80/20, 75/25, 70/30)
  - Preprocessing pipeline (numeric imputation + scaling, categorical one-hot)
  - Regression models: Linear, Decision Tree, Random Forest
  - Classification models: Logistic, Decision Tree, Random Forest
  - Evaluation metrics (MAE, MSE, RMSE, R² for regression;
                        Accuracy, Precision, Recall, F1, Confusion Matrix for classification)
  - Feature importance extraction
  - Model comparison helpers
  - Plotly visualisation helpers for ML results

No data leakage: fit is performed only on training data via sklearn Pipelines.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# scikit-learn imports — all wrapped in try/except for graceful absence
# ---------------------------------------------------------------------------
try:
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.impute import SimpleImputer

    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    from sklearn.metrics import (
        mean_absolute_error, mean_squared_error, r2_score,
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report,
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROBLEM_REGRESSION     = "regression"
PROBLEM_CLASSIFICATION = "classification"

SPLIT_OPTIONS = {
    "80% Train / 20% Test": 0.20,
    "75% Train / 25% Test": 0.25,
    "70% Train / 30% Test": 0.30,
}

REGRESSION_MODELS = {
    "Linear Regression":       "linear_regression",
    "Decision Tree Regressor": "decision_tree",
    "Random Forest Regressor": "random_forest",
}

CLASSIFICATION_MODELS = {
    "Logistic Regression":        "logistic_regression",
    "Decision Tree Classifier":   "decision_tree",
    "Random Forest Classifier":   "random_forest",
}

PLOTLY_TEMPLATE  = "plotly_white"
ACCENT_COLOR     = "#3b82f6"
SUCCESS_COLOR    = "#22c55e"
WARNING_COLOR    = "#f59e0b"
DANGER_COLOR     = "#ef4444"
SECONDARY_COLOR  = "#7c5cd8"
CAT_PALETTE      = [
    "#3b82f6", "#e879a0", "#10b981", "#f59e0b",
    "#7c5cd8", "#ef4444", "#0ea5e9", "#f97316",
    "#6366f1", "#14b8a6", "#84cc16", "#ec4899",
]
LAYOUT_DEFAULTS = dict(
    paper_bgcolor="#ffffff",
    plot_bgcolor="#f0f4f8",
    font=dict(family="-apple-system, Segoe UI, sans-serif", size=12, color="#1f2328"),
    margin=dict(t=55, b=55, l=65, r=25),
)


# ---------------------------------------------------------------------------
# Helper: empty Plotly figure
# ---------------------------------------------------------------------------
def _empty_plotly(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=14, color="#57606a"),
    )
    fig.update_layout(
        height=300, **LAYOUT_DEFAULTS,
        xaxis_visible=False, yaxis_visible=False,
    )
    return fig


# ---------------------------------------------------------------------------
# 1. Column classification
# ---------------------------------------------------------------------------
def classify_columns(df: pd.DataFrame) -> dict:
    """
    Returns:
      numeric_cols, categorical_cols, potential_targets_regression,
      potential_targets_classification
    """
    numeric_cols      = df.select_dtypes(include="number").columns.tolist()
    categorical_cols  = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # Regression targets: continuous numeric columns
    regression_targets = [
        c for c in numeric_cols
        if df[c].nunique() > 10
    ]

    # Classification targets: columns with 2–20 unique values
    classification_targets = [
        c for c in df.columns
        if 2 <= df[c].nunique() <= 20
    ]

    return {
        "numeric":    numeric_cols,
        "categorical": categorical_cols,
        "regression_targets":     regression_targets,
        "classification_targets": classification_targets,
    }


# ---------------------------------------------------------------------------
# 2. Build preprocessing pipeline
# ---------------------------------------------------------------------------
def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """
    Builds a ColumnTransformer that:
    - Imputes + scales numeric columns
    - Imputes + one-hot encodes categorical columns
    Fit must be called only on training data.
    """
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if num_cols:
        transformers.append(("num", numeric_pipeline, num_cols))
    if cat_cols:
        transformers.append(("cat", categorical_pipeline, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


# ---------------------------------------------------------------------------
# 3. Build estimator
# ---------------------------------------------------------------------------
def build_estimator(model_key: str, problem_type: str, random_state: int = 42):
    """Return an unfitted sklearn estimator."""
    if problem_type == PROBLEM_REGRESSION:
        if model_key == "linear_regression":
            return LinearRegression()
        elif model_key == "decision_tree":
            return DecisionTreeRegressor(max_depth=8, random_state=random_state)
        elif model_key == "random_forest":
            return RandomForestRegressor(n_estimators=100, max_depth=10,
                                         random_state=random_state, n_jobs=-1)
    else:  # classification
        if model_key == "logistic_regression":
            return LogisticRegression(max_iter=500, random_state=random_state)
        elif model_key == "decision_tree":
            return DecisionTreeClassifier(max_depth=8, random_state=random_state)
        elif model_key == "random_forest":
            return RandomForestClassifier(n_estimators=100, max_depth=10,
                                          random_state=random_state, n_jobs=-1)
    raise ValueError(f"Unknown model_key: {model_key}")


# ---------------------------------------------------------------------------
# 4. Train-test split
# ---------------------------------------------------------------------------
def split_data(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    test_size: float = 0.20,
    random_state: int = 42,
    stratify: bool = False,
) -> tuple:
    """
    Returns X_train, X_test, y_train, y_test.
    Drops rows where target is NaN before splitting.
    """
    df_model = df.dropna(subset=[target]).copy()
    X = df_model[features]
    y = df_model[target]

    stratify_col = y if stratify and y.nunique() <= 20 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 5. Full training + evaluation
# ---------------------------------------------------------------------------
def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_key: str,
    problem_type: str,
    random_state: int = 42,
) -> dict:
    """
    Builds pipeline, fits on training data only, evaluates on test data.
    Returns a results dict.
    """
    if not SKLEARN_AVAILABLE:
        return {"error": "scikit-learn is not installed."}

    preprocessor = build_preprocessor(X_train)
    estimator    = build_estimator(model_key, problem_type, random_state)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model",        estimator),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    result = {
        "model_key":    model_key,
        "problem_type": problem_type,
        "pipeline":     pipeline,
        "y_test":       y_test,
        "y_pred":       y_pred,
        "n_train":      len(X_train),
        "n_test":       len(X_test),
        "feature_names": X_train.columns.tolist(),
    }

    if problem_type == PROBLEM_REGRESSION:
        mae  = float(mean_absolute_error(y_test, y_pred))
        mse  = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        r2   = float(r2_score(y_test, y_pred))
        result.update({
            "MAE":  round(mae, 2),
            "MSE":  round(mse, 2),
            "RMSE": round(rmse, 2),
            "R2":   round(r2, 4),
        })
    else:
        # For multi-class: use weighted average
        avg = "binary" if len(np.unique(y_test)) == 2 else "weighted"
        acc  = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average=avg, zero_division=0))
        rec  = float(recall_score(y_test, y_pred, average=avg, zero_division=0))
        f1   = float(f1_score(y_test, y_pred, average=avg, zero_division=0))
        cm   = confusion_matrix(y_test, y_pred)
        labels = sorted(y_test.unique().tolist())
        result.update({
            "Accuracy":  round(acc, 4),
            "Precision": round(prec, 4),
            "Recall":    round(rec, 4),
            "F1":        round(f1, 4),
            "confusion_matrix": cm,
            "cm_labels": [str(l) for l in labels],
            "average":   avg,
        })

    return result


# ---------------------------------------------------------------------------
# 6. Feature importance extraction
# ---------------------------------------------------------------------------
def get_feature_importance(result: dict) -> pd.DataFrame:
    """
    Extract feature importance from a trained pipeline result.
    Returns DataFrame with columns: Feature, Importance.
    Sorted descending by |Importance|.
    """
    pipeline = result.get("pipeline")
    if pipeline is None:
        return pd.DataFrame()

    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]

    # Get feature names after transformation
    try:
        feature_names_out = preprocessor.get_feature_names_out()
    except Exception:
        feature_names_out = None

    importances = None

    # Tree-based models
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    # Linear models — use coefficients
    elif hasattr(model, "coef_"):
        coef = model.coef_
        if coef.ndim > 1:
            importances = np.abs(coef).mean(axis=0)
        else:
            importances = np.abs(coef)

    if importances is None or len(importances) == 0:
        return pd.DataFrame()

    if feature_names_out is not None and len(feature_names_out) == len(importances):
        names = feature_names_out
    else:
        names = [f"Feature {i}" for i in range(len(importances))]

    df_imp = pd.DataFrame({"Feature": names, "Importance": importances})
    df_imp = df_imp.sort_values("Importance", ascending=False).reset_index(drop=True)

    # Collapse one-hot dummies back to original feature name for readability
    df_imp["Feature"] = df_imp["Feature"].str.replace(r"^(num__|cat__)", "", regex=True)
    df_imp["Feature"] = df_imp["Feature"].str.replace(r"_x\d+$", "", regex=True)

    return df_imp.head(20)


# ---------------------------------------------------------------------------
# 7. Train multiple models for comparison
# ---------------------------------------------------------------------------
def compare_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    problem_type: str,
    random_state: int = 42,
) -> list[dict]:
    """
    Train all available models for the given problem type and return
    a list of result dicts sorted by primary metric (R² or F1).
    """
    if not SKLEARN_AVAILABLE:
        return []

    model_dict = REGRESSION_MODELS if problem_type == PROBLEM_REGRESSION else CLASSIFICATION_MODELS
    results = []
    for label, key in model_dict.items():
        try:
            res = train_and_evaluate(
                X_train, X_test, y_train, y_test, key, problem_type, random_state
            )
            res["model_label"] = label
            results.append(res)
        except Exception as e:
            results.append({
                "model_label": label,
                "model_key": key,
                "error": str(e),
            })

    # Sort: regression by R² desc, classification by F1 desc
    if problem_type == PROBLEM_REGRESSION:
        results.sort(key=lambda r: r.get("R2", -999), reverse=True)
    else:
        results.sort(key=lambda r: r.get("F1", -999), reverse=True)

    return results


# ===========================================================================
# PLOTLY VISUALISATION HELPERS
# ===========================================================================

# ---------------------------------------------------------------------------
# Actual vs Predicted (Regression)
# ---------------------------------------------------------------------------
def plot_actual_vs_predicted(result: dict, target_name: str = "Target") -> go.Figure:
    """Scatter plot of actual vs predicted values with reference line."""
    y_test = result.get("y_test")
    y_pred = result.get("y_pred")
    if y_test is None or y_pred is None:
        return _empty_plotly("No prediction data available.")

    y_test_arr = np.array(y_test)
    y_pred_arr = np.array(y_pred)
    errors     = y_pred_arr - y_test_arr

    min_val = float(min(y_test_arr.min(), y_pred_arr.min()))
    max_val = float(max(y_test_arr.max(), y_pred_arr.max()))

    fig = go.Figure()

    # Scatter points
    fig.add_trace(go.Scatter(
        x=y_test_arr.tolist(),
        y=y_pred_arr.tolist(),
        mode="markers",
        marker=dict(
            color=errors.tolist(),
            colorscale="RdYlBu",
            colorbar=dict(title="Error"),
            size=6,
            opacity=0.65,
            showscale=True,
        ),
        name="Predictions",
        hovertemplate=(
            f"Actual {target_name}: %{{x:,.0f}}<br>"
            f"Predicted {target_name}: %{{y:,.0f}}<br>"
            "Error: %{marker.color:,.0f}<extra></extra>"
        ),
    ))

    # Perfect prediction reference line
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        line=dict(color=DANGER_COLOR, dash="dash", width=2),
        name="Perfect Prediction",
        hoverinfo="skip",
    ))

    fig.update_layout(
        height=460,
        **LAYOUT_DEFAULTS,
        title=dict(
            text=f"Actual vs Predicted {target_name}",
            font=dict(size=14), x=0.5,
        ),
        xaxis=dict(title=f"Actual {target_name}", tickformat=",", gridcolor="#e2e8f0"),
        yaxis=dict(title=f"Predicted {target_name}", tickformat=",", gridcolor="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# Confusion Matrix Heatmap (Classification)
# ---------------------------------------------------------------------------
def plot_confusion_matrix(result: dict) -> go.Figure:
    """Annotated heatmap of the confusion matrix."""
    cm = result.get("confusion_matrix")
    labels = result.get("cm_labels", [])
    if cm is None:
        return _empty_plotly("No confusion matrix available.")

    # Normalised percentages for annotation
    cm_pct = cm.astype(float)
    row_sums = cm_pct.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm = cm_pct / row_sums * 100

    annotations = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annotations.append(dict(
                x=labels[j] if labels else str(j),
                y=labels[i] if labels else str(i),
                text=f"{cm[i,j]:,}<br>({cm_norm[i,j]:.1f}%)",
                showarrow=False,
                font=dict(size=12, color="#1f2328"),
                xref="x", yref="y",
            ))

    fig = go.Figure(go.Heatmap(
        z=cm_norm.tolist(),
        x=labels if labels else list(range(cm.shape[1])),
        y=labels if labels else list(range(cm.shape[0])),
        colorscale="Blues",
        showscale=True,
        colorbar=dict(title="Row %"),
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z:.1f}%<extra></extra>",
    ))

    fig.update_layout(
        height=max(380, 60 * len(labels) + 100),
        **LAYOUT_DEFAULTS,
        title=dict(text="Confusion Matrix", font=dict(size=14), x=0.5),
        xaxis=dict(title="Predicted Label"),
        yaxis=dict(title="Actual Label", autorange="reversed"),
        annotations=annotations,
    )
    return fig


# ---------------------------------------------------------------------------
# Feature Importance Bar Chart
# ---------------------------------------------------------------------------
def plot_feature_importance(importance_df: pd.DataFrame, model_name: str = "Model") -> go.Figure:
    """Horizontal bar chart of feature importance (top 15)."""
    if importance_df.empty:
        return _empty_plotly("Feature importance not available for this model.")

    top15 = importance_df.head(15).sort_values("Importance", ascending=True)
    max_imp = top15["Importance"].max()
    colors = [
        "#ef4444" if v == max_imp else ACCENT_COLOR
        for v in top15["Importance"]
    ]

    fig = go.Figure(go.Bar(
        x=top15["Importance"].tolist(),
        y=top15["Feature"].tolist(),
        orientation="h",
        marker_color=colors,
        marker_line=dict(color="#1d4ed8", width=0.6),
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        text=[f"{v:.4f}" for v in top15["Importance"]],
        textposition="outside",
        textfont=dict(size=10, color="#1f2328"),
    ))
    fig.update_layout(
        height=max(380, 40 * len(top15) + 120),
        **LAYOUT_DEFAULTS,
        title=dict(text=f"Feature Importance — {model_name}", font=dict(size=14), x=0.5),
        xaxis=dict(title="Importance Score", gridcolor="#e2e8f0"),
        yaxis=dict(title="Feature"),
    )
    return fig


# ---------------------------------------------------------------------------
# Model Comparison Bar Chart
# ---------------------------------------------------------------------------
def plot_model_comparison(comparison_results: list[dict], problem_type: str) -> go.Figure:
    """Grouped bar chart comparing model metrics."""
    if not comparison_results:
        return _empty_plotly("No comparison data available.")

    valid = [r for r in comparison_results if "error" not in r]
    if not valid:
        return _empty_plotly("All models failed to train.")

    model_names = [r["model_label"] for r in valid]

    if problem_type == PROBLEM_REGRESSION:
        metrics = {
            "MAE":  [r.get("MAE", 0) for r in valid],
            "RMSE": [r.get("RMSE", 0) for r in valid],
            "R²":   [r.get("R2", 0) for r in valid],
        }
        metric_colors = [DANGER_COLOR, WARNING_COLOR, SUCCESS_COLOR]
    else:
        metrics = {
            "Accuracy":  [r.get("Accuracy", 0) for r in valid],
            "Precision": [r.get("Precision", 0) for r in valid],
            "Recall":    [r.get("Recall", 0) for r in valid],
            "F1-score":  [r.get("F1", 0) for r in valid],
        }
        metric_colors = [ACCENT_COLOR, SECONDARY_COLOR, WARNING_COLOR, SUCCESS_COLOR]

    fig = go.Figure()
    for (metric_name, values), color in zip(metrics.items(), metric_colors):
        fig.add_trace(go.Bar(
            name=metric_name,
            x=model_names,
            y=values,
            marker_color=color,
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
            textfont=dict(size=10),
            hovertemplate=f"<b>%{{x}}</b><br>{metric_name}: %{{y:.4f}}<extra></extra>",
        ))

    fig.update_layout(
        barmode="group",
        height=440,
        **LAYOUT_DEFAULTS,
        title=dict(text="Model Comparison (Test Set Performance)", font=dict(size=14), x=0.5),
        xaxis=dict(title="Model"),
        yaxis=dict(title="Metric Value", gridcolor="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# Regression Error Distribution
# ---------------------------------------------------------------------------
def plot_error_distribution(result: dict) -> go.Figure:
    """Histogram of prediction errors (residuals)."""
    y_test = result.get("y_test")
    y_pred = result.get("y_pred")
    if y_test is None or y_pred is None:
        return _empty_plotly("No error data available.")

    errors = np.array(y_pred) - np.array(y_test)
    mean_e = float(errors.mean())
    std_e  = float(errors.std())

    fig = go.Figure(go.Histogram(
        x=errors.tolist(),
        marker_color=SECONDARY_COLOR,
        marker_line=dict(color="#ffffff", width=0.6),
        opacity=0.8,
        nbinsx=30,
        name="Residuals",
        hovertemplate="Error: %{x:,.0f}<br>Count: %{y:,}<extra></extra>",
    ))
    fig.add_vline(x=0, line_dash="dash", line_color=DANGER_COLOR, line_width=2,
                  annotation=dict(text="Zero error", font=dict(color=DANGER_COLOR, size=11),
                                  yref="paper", y=0.95, showarrow=False))
    fig.add_vline(x=mean_e, line_dash="dot", line_color=WARNING_COLOR, line_width=2,
                  annotation=dict(text=f"Mean: {mean_e:,.0f}",
                                  font=dict(color=WARNING_COLOR, size=11),
                                  yref="paper", y=0.86, showarrow=False))

    fig.update_layout(
        height=380,
        **LAYOUT_DEFAULTS,
        title=dict(text="Prediction Error Distribution (Residuals)", font=dict(size=14), x=0.5),
        xaxis=dict(title="Prediction Error (Predicted − Actual)", tickformat=",",
                   gridcolor="#e2e8f0"),
        yaxis=dict(title="Count", gridcolor="#e2e8f0"),
    )
    return fig


# ---------------------------------------------------------------------------
# Metric explanations
# ---------------------------------------------------------------------------
METRIC_EXPLANATIONS = {
    "MAE": (
        "**Mean Absolute Error (MAE):** Average absolute difference between predicted "
        "and actual values. Lower is better. Expressed in the same unit as the target variable."
    ),
    "RMSE": (
        "**Root Mean Squared Error (RMSE):** Square root of the average squared errors. "
        "Penalises large errors more than MAE. Lower is better. Same unit as the target."
    ),
    "R2": (
        "**R² (R-squared):** Proportion of variance in the target explained by the model. "
        "1.0 = perfect prediction. 0.0 = model does no better than predicting the mean. "
        "Negative = worse than predicting the mean. Higher is better."
    ),
    "Accuracy": (
        "**Accuracy:** Proportion of all predictions that are correct. "
        "Can be misleading with imbalanced classes."
    ),
    "Precision": (
        "**Precision:** Of all positive predictions, how many are actually positive. "
        "High precision = few false positives."
    ),
    "Recall": (
        "**Recall (Sensitivity):** Of all actual positives, how many did the model catch. "
        "High recall = few false negatives."
    ),
    "F1": (
        "**F1-score:** Harmonic mean of Precision and Recall. "
        "Useful when you want balance between the two. Higher is better."
    ),
}


# ---------------------------------------------------------------------------
# Generate ML insights text
# ---------------------------------------------------------------------------
def generate_ml_insights(
    result: dict,
    importance_df: pd.DataFrame,
    target_name: str,
) -> list[dict]:
    """
    Returns a list of insight dicts with keys: title, finding, evidence, recommendation.
    """
    insights = []
    problem_type = result.get("problem_type")

    # 1. Best-performing metric insight
    if problem_type == PROBLEM_REGRESSION:
        r2    = result.get("R2", 0)
        rmse  = result.get("RMSE", 0)
        mae   = result.get("MAE", 0)
        n_test = result.get("n_test", 0)
        perf_desc = (
            "strong" if r2 > 0.75 else
            "moderate" if r2 > 0.50 else
            "weak"
        )
        insights.append({
            "title": f"Model Performance on {target_name} Prediction",
            "finding": (
                f"The model explains **{r2*100:.1f}%** of variance in {target_name} "
                f"on unseen test data (R² = {r2}). "
                f"This is a **{perf_desc}** fit."
            ),
            "evidence": (
                f"R² = {r2} | MAE = {mae:,.0f} | RMSE = {rmse:,.0f} | "
                f"Test set size = {n_test:,} records"
            ),
            "recommendation": (
                f"{'The model appears reliable for estimation purposes. Consider using it for scenario analysis.' if r2 > 0.75 else 'The model has limited predictive power. Consider adding more features or collecting more data.'}"
            ),
        })
    else:
        acc = result.get("Accuracy", 0)
        f1  = result.get("F1", 0)
        n_test = result.get("n_test", 0)
        perf_desc = "strong" if acc > 0.80 else "moderate" if acc > 0.65 else "weak"
        insights.append({
            "title": f"Classification Performance on {target_name}",
            "finding": (
                f"The model achieves **{acc*100:.1f}% accuracy** on unseen test data. "
                f"This is a **{perf_desc}** result."
            ),
            "evidence": (
                f"Accuracy = {acc:.4f} | F1-score = {f1:.4f} | "
                f"Test set size = {n_test:,} records"
            ),
            "recommendation": (
                "High accuracy suggests the model has learnt meaningful patterns. Verify performance is consistent across all classes (check the confusion matrix)."
                if acc > 0.80 else
                "Moderate accuracy — examine which classes are being misclassified. Consider feature engineering or a more complex model."
            ),
        })

    # 2. Top features
    if not importance_df.empty:
        top3 = importance_df.head(3)["Feature"].tolist()
        top1_imp = importance_df.iloc[0]["Importance"]
        insights.append({
            "title": "Most Influential Features",
            "finding": (
                f"The top 3 most influential features for predicting **{target_name}** are: "
                + ", ".join(f"**{f}**" for f in top3) + "."
            ),
            "evidence": (
                f"Top feature '{top3[0]}' has an importance score of {top1_imp:.4f}. "
                "Feature importance reflects predictive contribution within this model — "
                "it does not establish causal relationships."
            ),
            "recommendation": (
                "Focus data collection and policy attention on these variables. "
                "They are the strongest predictors in this model but may not be the underlying causes."
            ),
        })

    # 3. Data leakage / reliability
    n_train = result.get("n_train", 0)
    n_test  = result.get("n_test", 0)
    insights.append({
        "title": "Data Reliability Note",
        "finding": (
            f"The model was trained on **{n_train:,}** records and evaluated on "
            f"**{n_test:,}** held-out test records (never seen during training)."
        ),
        "evidence": "No data leakage: preprocessing pipeline was fit only on training data.",
        "recommendation": (
            "Results should be interpreted in the context of this dataset only. "
            "Models trained on small samples may not generalise to other populations. "
            "Collect more data to improve reliability."
            if n_train < 500 else
            "Sample size is adequate. Performance on the test set is a reliable estimate of real-world performance on similar data."
        ),
    })

    return insights
