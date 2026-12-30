"""
Інтерактивний веб-застосунок Streamlit для демонстрації курсової роботи:
«Прогнозування відтоку клієнтів телекомунікаційного оператора на основі ансамблевих методів класифікації зі звітом про інтерпретованість».

Усі метрики, пороги та рисунки завантажуються динамічно з outputs/metrics_summary.json та outputs/figures/.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import (
    CATEGORICAL_FEATURES,
    CONTRACT_LABELS_UA,
    INTERNET_LABELS_UA,
    NUMERIC_FEATURES,
    PAYMENT_LABELS_UA,
    get_feature_label_ua,
    load_and_clean_data,
)
from src.modeling import RANDOM_STATE, build_preprocessor

# ---------------------------------------------------------------------------
# Paths & Palette (unified with presentation and 300 DPI Matplotlib figures)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_CLEAN_PATH = ROOT_DIR / "data" / "telco_churn_clean.csv"
OUTPUTS_DIR = ROOT_DIR / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
METRICS_PATH = OUTPUTS_DIR / "metrics_summary.json"
HTML_REPORT_PATH = OUTPUTS_DIR / "interpretability_report.html"

LR_MODEL_PATH = MODELS_DIR / "logreg_pipeline.joblib"
RF_MODEL_PATH = MODELS_DIR / "rf_pipeline.joblib"
SHAP_BG_PATH = MODELS_DIR / "shap_background.joblib"

COL_NAVY = "#1B365D"
COL_RF = "#2E8B57"
COL_RISK = "#C0392B"
COL_BG = "#F8FAFC"
COL_PANEL = "#EEF2F6"
COL_TEXT = "#0F172A"
COL_MUTED = "#475569"

st.set_page_config(
    page_title="Прогнозування відтоку клієнтів | ML-дашборд",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean CSS matching the presentation aesthetic
st.markdown(
    f"""
    <style>
      .stApp {{
          background-color: {COL_BG};
          color: {COL_TEXT};
      }}
      .main-header {{
          background: linear-gradient(90deg, {COL_NAVY} 0%, #244775 100%);
          color: #FFFFFF;
          padding: 1.05rem 1.45rem;
          border-radius: 10px;
          margin-bottom: 1rem;
          border-left: 6px solid {COL_RF};
      }}
      .main-header h1 {{
          margin: 0;
          font-size: 1.45rem;
          font-weight: 700;
          color: #FFFFFF;
      }}
      .main-header p {{
          margin: 0.25rem 0 0 0;
          font-size: 0.92rem;
          color: #E2E8F0;
      }}
      .kpi-box {{
          background: #FFFFFF;
          border: 1px solid #D5DEE8;
          border-top: 4px solid {COL_NAVY};
          border-radius: 8px;
          padding: 0.85rem 1rem;
          margin-bottom: 0.6rem;
      }}
      .kpi-box.rf {{ border-top-color: {COL_RF}; }}
      .kpi-box.risk {{ border-top-color: {COL_RISK}; }}
      .kpi-title {{
          font-size: 0.82rem;
          font-weight: 600;
          color: {COL_MUTED};
          margin-bottom: 0.2rem;
      }}
      .kpi-val {{
          font-size: 1.95rem;
          font-weight: 800;
          line-height: 1.15;
          margin-bottom: 0.35rem;
      }}
      .badge-risk {{
          display: inline-block;
          background: #FDECEA;
          color: {COL_RISK};
          border: 1px solid #F5C2C0;
          padding: 0.22rem 0.65rem;
          border-radius: 999px;
          font-size: 0.8rem;
          font-weight: 700;
      }}
      .badge-safe {{
          display: inline-block;
          background: #EAF6EF;
          color: {COL_RF};
          border: 1px solid #B7DEC9;
          padding: 0.22rem 0.65rem;
          border-radius: 999px;
          font-size: 0.8rem;
          font-weight: 700;
      }}
      .rec-card {{
          background: #FFFFFF;
          border: 1px solid #D5DEE8;
          border-left: 4px solid {COL_RF};
          border-radius: 6px;
          padding: 0.65rem 0.9rem;
          margin-bottom: 0.5rem;
          font-size: 0.92rem;
      }}
      .rec-card.high {{
          border-left-color: {COL_RISK};
      }}
      div[data-testid="stMetric"] {{
          background: #FFFFFF;
          border: 1px solid #D5DEE8;
          border-radius: 8px;
          padding: 0.7rem 0.85rem;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached loaders & SHAP explainers (fast startup < 2s)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_metrics() -> Dict[str, Any]:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_dataset_clean() -> pd.DataFrame:
    if not DATA_CLEAN_PATH.exists():
        load_and_clean_data()
    df = pd.read_csv(DATA_CLEAN_PATH)
    df["customerID"] = df["customerID"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_html_report() -> bytes:
    return HTML_REPORT_PATH.read_bytes() if HTML_REPORT_PATH.exists() else b""


def _fit_models_in_memory() -> Tuple[Pipeline, Pipeline, np.ndarray, List[str]]:
    """
    Cross-platform fallback (e.g. Linux Streamlit Cloud when Windows-pickled Tree cannot unpickle):
    fits the exact tuned pipelines from metrics_summary.json in memory (~1-2s, no disk writes).
    """
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    hp_lr = dict(metrics["modeling"]["hyperparameters"]["logistic_regression"]["best_params"])
    hp_rf = dict(metrics["modeling"]["hyperparameters"]["random_forest"]["best_params"])

    df = pd.read_csv(DATA_CLEAN_PATH)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = df["Churn"].astype(int)

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Handle sklearn <1.8 vs >=1.8 LogisticRegression penalty/l1_ratio API cleanly
    lr_sig = inspect.signature(LogisticRegression.__init__).parameters
    lr_kwargs: Dict[str, Any] = {
        "C": hp_lr.get("C", 10.0),
        "class_weight": hp_lr.get("class_weight", None),
        "solver": "saga",
        "max_iter": 3000,
        "tol": 1e-4,
        "random_state": RANDOM_STATE,
    }
    l1_val = hp_lr.get("l1_ratio", 0.0)
    if "penalty" not in lr_sig or lr_sig["penalty"].default == "deprecated":
        lr_kwargs["l1_ratio"] = l1_val
    else:
        if l1_val == 0.0:
            lr_kwargs["penalty"] = "l2"
        elif l1_val == 1.0:
            lr_kwargs["penalty"] = "l1"
        else:
            lr_kwargs["penalty"] = "elasticnet"
            lr_kwargs["l1_ratio"] = l1_val

    lr_pipe = Pipeline(
        steps=[("preprocessor", build_preprocessor()), ("model", LogisticRegression(**lr_kwargs))]
    )
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **hp_rf)),
        ]
    )

    lr_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    feature_names = list(lr_pipe.named_steps["preprocessor"].get_feature_names_out())
    X_train_proc = np.asarray(lr_pipe.named_steps["preprocessor"].transform(X_train), dtype=float)
    rng_bg = np.random.default_rng(RANDOM_STATE)
    bg_idx = rng_bg.choice(len(X_train_proc), size=min(300, len(X_train_proc)), replace=False)
    X_bg = np.asarray(X_train_proc[bg_idx], dtype=float)
    return lr_pipe, rf_pipe, X_bg, feature_names


@st.cache_resource(show_spinner="Завантаження навчених моделей та SHAP Explainer...")
def load_models_and_explainers() -> Dict[str, Any]:
    lr_pipe = rf_pipe = X_bg = feature_names = None
    if LR_MODEL_PATH.exists() and RF_MODEL_PATH.exists() and SHAP_BG_PATH.exists():
        try:
            lr_pipe = joblib.load(LR_MODEL_PATH)
            rf_pipe = joblib.load(RF_MODEL_PATH)
            bg_payload = joblib.load(SHAP_BG_PATH)
            X_bg = np.asarray(bg_payload["X_background_proc"], dtype=float)
            feature_names = list(bg_payload["feature_names"])
        except Exception:
            # Windows-pickled sklearn Tree cannot unpickle on 64-bit Linux -> refit cleanly in memory
            lr_pipe, rf_pipe, X_bg, feature_names = _fit_models_in_memory()
    else:
        lr_pipe, rf_pipe, X_bg, feature_names = _fit_models_in_memory()

    lr_model = lr_pipe.named_steps["model"]
    rf_model = rf_pipe.named_steps["model"]

    lr_masker = shap.maskers.Independent(X_bg, max_samples=len(X_bg))
    lr_explainer = shap.LinearExplainer(lr_model, lr_masker)
    rf_explainer = shap.TreeExplainer(rf_model)

    return {
        "lr_pipe": lr_pipe,
        "rf_pipe": rf_pipe,
        "lr_explainer": lr_explainer,
        "rf_explainer": rf_explainer,
        "feature_names": feature_names,
    }


# ---------------------------------------------------------------------------
# Pure inference & local SHAP helpers (directly testable in smoke tests)
# ---------------------------------------------------------------------------
def _extract_class1_shap_row(raw_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions into 1D array (n_features,) for class 1."""
    if isinstance(raw_values, list):
        arr = np.asarray(raw_values[1], dtype=float)
    else:
        arr = np.asarray(raw_values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return arr[0] if arr.ndim == 2 else arr.ravel()


def _extract_base_value(expected_value: Any) -> float:
    arr = np.asarray(expected_value, dtype=float).ravel()
    return float(arr[1] if len(arr) >= 2 else arr[0])


def predict_and_explain(
    profile_row: Dict[str, Any],
    bundle: Dict[str, Any],
) -> Dict[str, Any]:
    """Run real-time inference and compute local SHAP vectors for both models."""
    X_single = pd.DataFrame([profile_row])
    lr_pipe = bundle["lr_pipe"]
    rf_pipe = bundle["rf_pipe"]
    feature_names = bundle["feature_names"]

    prob_lr = float(lr_pipe.predict_proba(X_single)[0, 1])
    prob_rf = float(rf_pipe.predict_proba(X_single)[0, 1])

    X_proc = np.asarray(lr_pipe.named_steps["preprocessor"].transform(X_single), dtype=float)

    sv_lr = _extract_class1_shap_row(bundle["lr_explainer"].shap_values(X_proc))
    base_lr = _extract_base_value(bundle["lr_explainer"].expected_value)

    sv_rf = _extract_class1_shap_row(bundle["rf_explainer"].shap_values(X_proc))
    base_rf = _extract_base_value(bundle["rf_explainer"].expected_value)

    return {
        "prob_lr": prob_lr,
        "prob_rf": prob_rf,
        "shap_lr": sv_lr,
        "base_lr": base_lr,
        "shap_rf": sv_rf,
        "base_rf": base_rf,
        "feature_names": feature_names,
    }


def make_local_shap_figure(
    shap_values: np.ndarray,
    feature_names: List[str],
    model_key: str,
    prob: float,
    base_value: float,
    top_n: int = 8,
) -> plt.Figure:
    """Create a crisp Ukrainian horizontal bar chart of top-N local SHAP contributors."""
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]

    abs_vals = np.abs(shap_values)
    top_idx = np.argsort(abs_vals)[-top_n:]  # ascending for horizontal barh
    vals = shap_values[top_idx]
    labels = [get_feature_label_ua(feature_names[i]) for i in top_idx]

    safe_color = COL_NAVY if model_key == "lr" else COL_RF
    colors = [COL_RISK if v > 0 else safe_color for v in vals]

    fig, ax = plt.subplots(figsize=(8.6, 4.15), facecolor=COL_BG)
    ax.set_facecolor(COL_BG)

    bars = ax.barh(range(len(top_idx)), vals, color=colors, height=0.64, alpha=0.92)
    ax.axvline(0.0, color="#334155", linewidth=1.15)
    ax.grid(axis="x", color="#D5DEE8", linestyle="--", linewidth=0.65, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")

    max_abs = max(float(np.max(np.abs(vals))), 0.05 if model_key == "rf" else 0.15)
    ax.set_xlim(-max_abs * 1.40, max_abs * 1.40)

    for bar, v in zip(bars, vals):
        offset = max_abs * 0.04
        ha = "left" if v >= 0 else "right"
        ax.text(
            v + (offset if v >= 0 else -offset),
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.9,
            fontweight="bold",
            color=COL_RISK if v > 0 else safe_color,
        )

    ax.set_yticks(range(len(top_idx)))
    ax.set_yticklabels(labels, fontsize=9.4, color=COL_TEXT)
    if model_key == "lr":
        ax.set_xlabel("Внесок LinearSHAP (у логарифмі шансів, log-odds)", fontsize=9.5, color=COL_TEXT)
        ax.set_title(
            f"Локальне пояснення Логістичної регресії: P(відтік) = {prob:.1%}  |  базове E[f(x)] = {base_value:.2f}",
            fontsize=10.8,
            fontweight="bold",
            color=COL_NAVY,
            pad=10,
        )
    else:
        ax.set_xlabel("Внесок TreeSHAP (Δ ймовірності відтоку)", fontsize=9.5, color=COL_TEXT)
        ax.set_title(
            f"Локальне пояснення Random Forest: P(відтік) = {prob:.1%}  |  базове E[f(x)] = {base_value:.1%}",
            fontsize=10.8,
            fontweight="bold",
            color=COL_RF,
            pad=10,
        )

    fig.tight_layout()
    return fig


def build_recommendations(profile: Dict[str, Any], prob: float, threshold: float) -> List[Tuple[str, str]]:
    """Generate 2-3 tailored Ukrainian retention recommendations based on profile risk drivers."""
    recs: List[Tuple[str, str]] = []
    if profile["Contract"] == "Month-to-month":
        recs.append(
            (
                "high",
                "Перехід із помісячного на річний контракт: запропонуйте знижку 10–15% або фіксацію тарифу на 12 міс. "
                "замість помісячної оплати — це найсильніший фактор зниження ризику відтоку.",
            )
        )
    if profile["InternetService"] == "Fiber optic" and float(profile["MonthlyCharges"]) >= 70.0:
        recs.append(
            (
                "high",
                "Аудит тарифу Fiber optic (> $70/міс.): перевірте стабільність каналу та запропонуйте пакетну оптимізацію "
                "ціни, щоб підвищити сприйману цінність послуги.",
            )
        )
    if profile["InternetService"] != "No" and (
        profile["OnlineSecurity"] == "No" or profile["TechSupport"] == "No"
    ):
        missing = []
        if profile["OnlineSecurity"] == "No":
            missing.append("OnlineSecurity")
        if profile["TechSupport"] == "No":
            missing.append("TechSupport")
        recs.append(
            (
                "high" if prob >= threshold else "normal",
                f"Підключення захисних опцій ({', '.join(missing)}): надайте 3 місяці безкоштовного тестування — "
                "клієнти з цими сервісами демонструють майже втричі нижчий відтік.",
            )
        )
    if profile["PaymentMethod"] == "Electronic check":
        recs.append(
            (
                "normal",
                "Міграція на автоплатіж: запропонуйте одноразовий бонус за перехід з електронного чеку "
                "на автоматичне банківське або карткове списання.",
            )
        )
    if int(profile["tenure"]) <= 12:
        recs.append(
            (
                "high" if prob >= threshold else "normal",
                "Пріоритетний онбординг (стаж ≤ 12 міс.): організуйте контрольний дзвінок підтримки — "
                "найвища ймовірність відтоку припадає саме на перший рік користування.",
            )
        )

    if not recs:
        if prob >= threshold:
            recs.append(
                (
                    "high",
                    "Профіль вище робочого порогу: проведіть персональне опитування задоволеності та "
                    "перевірте історію звернень до сервісної підтримки.",
                )
            )
        else:
            recs.append(
                (
                    "normal",
                    "Низький ризик відтоку: агресивні знижки недоцільні. Рекомендовано стандартну програму "
                    "лояльності та періодичний моніторинг якості сервісу.",
                )
            )
            recs.append(
                (
                    "normal",
                    "Потенціал допродажу (cross-sell): клієнт є надійною базою для пропозицій додаткових "
                    "цифрових або сімейних сервісів без загрози втрати.",
                )
            )

    return recs[:3]


# ---------------------------------------------------------------------------
# Client presets
# ---------------------------------------------------------------------------
PRESETS: Dict[str, Dict[str, Any]] = {
    "high_risk": {
        "gender": "Male",
        "SeniorCitizen": "Yes",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 94.5,
        "TotalCharges": 189.0,
    },
    "loyal": {
        "gender": "Female",
        "SeniorCitizen": "No",
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 64.0,
        "TotalCharges": 3840.0,
    },
    "borderline": {
        "gender": "Male",
        "SeniorCitizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 16,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 75.0,
        "TotalCharges": 1200.0,
    },
}

YES_NO_UA = {"Yes": "Так", "No": "Ні"}
GENDER_UA = {"Male": "Чоловіча", "Female": "Жіноча"}
MULTI_UA = {"No": "Ні", "Yes": "Так", "No phone service": "Немає тел. зв'язку"}
OPT_UA = {"No": "Ні", "Yes": "Так", "No internet service": "Немає інтернету"}


def _apply_profile_to_state(profile: Dict[str, Any], auto_total: bool = True) -> None:
    for k, v in profile.items():
        st.session_state[f"sim_{k}"] = v
    st.session_state["sim_auto_total"] = auto_total


def _init_session_state(default_threshold: float) -> None:
    if "threshold" not in st.session_state:
        st.session_state["threshold"] = float(default_threshold)
    if "sim_Contract" not in st.session_state:
        _apply_profile_to_state(PRESETS["high_risk"], auto_total=True)


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main() -> None:
    metrics = load_metrics()
    df_clean = load_dataset_clean()
    bundle = load_models_and_explainers()

    data_meta = metrics["data"]
    mod = metrics["modeling"]
    interp = metrics["interpretability"]
    tm = mod["test_metrics"]
    thresholds_lr = mod["thresholds"]["logistic_regression"]
    thresholds_rf = mod["thresholds"]["random_forest"]

    _init_session_state(default_threshold=thresholds_lr["f1_optimal"])

    # Header banner
    st.markdown(
        """
        <div class="main-header">
            <h1>Прогнозування відтоку клієнтів: Логістична регресія vs Random Forest</h1>
            <p>Інтерактивна демонстрація курсової роботи · Звіт про інтерпретованість (Odds Ratios · Permutation · TreeSHAP · PDP/ICE)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Sidebar
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🎓 Курсова робота")
        st.markdown(
            "**Виконав:** солдат Сехін Нікіта Сергійович (241 н.г.)  \n"
            "**Керівник:** майор Устинов Дмитро Андрійович  \n"
            "**ЗВО:** ВІТІ імені Героїв Крут · Київ, 2026"
        )
        st.divider()

        st.markdown("### 🎚️ Поріг класифікації")
        f1_thr = float(thresholds_lr["f1_optimal"])
        biz_thr = float(thresholds_lr["business_optimal"])

        c_p1, c_p2 = st.columns(2)
        with c_p1:
            if st.button("Стандарт (0.50)", use_container_width=True):
                st.session_state["threshold"] = 0.50
        with c_p2:
            if st.button(f"F1 ({f1_thr:.2f})", use_container_width=True):
                st.session_state["threshold"] = round(f1_thr, 2)
        if st.button(f"Бізнес 5:1 ({biz_thr:.3f})", use_container_width=True):
            st.session_state["threshold"] = round(biz_thr, 2)

        threshold = st.slider(
            "Робочий поріг τ",
            min_value=0.05,
            max_value=0.95,
            step=0.01,
            key="threshold",
            help="Клієнт позначається як ризик відтоку, якщо P(відтік) ≥ τ.",
        )
        st.caption(
            f"OOF-пороги LogReg: τ_F1 = **{thresholds_lr['f1_optimal']:.2f}**, "
            f"τ_бізнес = **{thresholds_lr['business_optimal']:.3f}** | "
            f"RF: τ_F1 = **{thresholds_rf['f1_optimal']:.2f}**, "
            f"τ_бізнес = **{thresholds_rf['business_optimal']:.2f}**"
        )
        st.divider()

        html_bytes = load_html_report()
        if html_bytes:
            st.download_button(
                label="📄 Завантажити HTML-звіт (XAI)",
                data=html_bytes,
                file_name="interpretability_report.html",
                mime="text/html",
                use_container_width=True,
            )

    # -----------------------------------------------------------------------
    # Tabs
    # -----------------------------------------------------------------------
    tab_sim, tab_comp, tab_xai, tab_eda = st.tabs(
        [
            "🎯 Live-симулятор клієнта (Прогноз + SHAP)",
            "📊 Порівняння моделей (Baseline vs LogReg vs RF)",
            "🔍 Звіт про інтерпретованість",
            "🗂️ Дані та EDA",
        ]
    )

    # =======================================================================
    # TAB 1: Live Client Simulator
    # =======================================================================
    with tab_sim:
        st.markdown("#### Швидкі пресети та реальні кейси з тестової вибірки")
        error_cases = interp["error_analysis_cases"]
        case_map = {
            f"{c['case_type']} · {c['customer_id']} (факт={c['actual_churn']}, P_RF={c['prob_rf']:.2f})": c
            for c in error_cases
        }

        b1, b2, b3, b4, b5 = st.columns([1.2, 1.1, 1.1, 2.2, 0.95])
        with b1:
            if st.button("🔴 Високий ризик", use_container_width=True):
                _apply_profile_to_state(PRESETS["high_risk"], auto_total=False)
                st.rerun()
        with b2:
            if st.button("🟢 Лояльний клієнт", use_container_width=True):
                _apply_profile_to_state(PRESETS["loyal"], auto_total=False)
                st.rerun()
        with b3:
            if st.button("🟡 Прикордонний", use_container_width=True):
                _apply_profile_to_state(PRESETS["borderline"], auto_total=False)
                st.rerun()
        with b4:
            selected_case_lbl = st.selectbox(
                "Реальний кейс Error Analysis (TP / FN / FP)",
                options=list(case_map.keys()),
                label_visibility="collapsed",
            )
        with b5:
            if st.button("Завантажити", use_container_width=True):
                cid = case_map[selected_case_lbl]["customer_id"]
                row_match = df_clean[df_clean["customerID"] == cid]
                if not row_match.empty:
                    rec = row_match.iloc[0].to_dict()
                    rec.pop("customerID", None)
                    rec.pop("Churn", None)
                    rec["tenure"] = int(rec["tenure"])
                    rec["MonthlyCharges"] = float(rec["MonthlyCharges"])
                    rec["TotalCharges"] = float(rec["TotalCharges"])
                    _apply_profile_to_state(rec, auto_total=False)
                    st.rerun()

        st.markdown("#### Параметри клієнта")
        col_c1, col_c2, col_c3 = st.columns(3)

        with col_c1:
            st.markdown("**📄 Контракт та оплата**")
            contract = st.selectbox(
                "Тип контракту",
                options=list(CONTRACT_LABELS_UA.keys()),
                format_func=lambda k: CONTRACT_LABELS_UA[k],
                key="sim_Contract",
            )
            payment_method = st.selectbox(
                "Спосіб оплати",
                options=list(PAYMENT_LABELS_UA.keys()),
                format_func=lambda k: PAYMENT_LABELS_UA[k],
                key="sim_PaymentMethod",
            )
            paperless = st.selectbox(
                "Безпаперовий білінг",
                options=["Yes", "No"],
                format_func=lambda k: YES_NO_UA[k],
                key="sim_PaperlessBilling",
            )
            with st.expander("Демографія (за замовчуванням)", expanded=False):
                senior = st.selectbox(
                    "Старший вік (65+)",
                    options=["No", "Yes"],
                    format_func=lambda k: YES_NO_UA[k],
                    key="sim_SeniorCitizen",
                )
                gender = st.selectbox(
                    "Стать",
                    options=["Male", "Female"],
                    format_func=lambda k: GENDER_UA[k],
                    key="sim_gender",
                )
                partner = st.selectbox(
                    "Наявність партнера",
                    options=["No", "Yes"],
                    format_func=lambda k: YES_NO_UA[k],
                    key="sim_Partner",
                )
                dependents = st.selectbox(
                    "Наявність утриманців",
                    options=["No", "Yes"],
                    format_func=lambda k: YES_NO_UA[k],
                    key="sim_Dependents",
                )

        with col_c2:
            st.markdown("**⏳ Стаж та витрати**")
            tenure = st.slider("Стаж клієнта (міс.)", min_value=0, max_value=72, step=1, key="sim_tenure")
            monthly_charges = st.slider(
                "Щомісячний платіж ($)",
                min_value=18.0,
                max_value=120.0,
                step=0.5,
                key="sim_MonthlyCharges",
            )
            auto_total = st.checkbox("Авторозрахунок TotalCharges (стаж × платіж)", key="sim_auto_total")
            if auto_total:
                total_charges = round(float(tenure) * float(monthly_charges), 2)
                st.number_input(
                    "Загальні витрати ($)",
                    min_value=0.0,
                    max_value=10000.0,
                    value=total_charges,
                    disabled=True,
                )
            else:
                total_charges = st.number_input(
                    "Загальні витрати ($)",
                    min_value=0.0,
                    max_value=10000.0,
                    step=10.0,
                    key="sim_TotalCharges",
                )

        with col_c3:
            st.markdown("**🌐 Підключені послуги**")
            internet_service = st.selectbox(
                "Тип інтернету",
                options=list(INTERNET_LABELS_UA.keys()),
                format_func=lambda k: INTERNET_LABELS_UA[k],
                key="sim_InternetService",
            )
            no_net = internet_service == "No"
            if no_net:
                online_security = "No internet service"
                tech_support = "No internet service"
                streaming_tv = "No internet service"
                online_backup = "No internet service"
                device_protection = "No internet service"
                streaming_movies = "No internet service"
                st.caption("Для профілю без інтернету супутні інтернет-опції автоматично вимкнені.")
            else:
                opts = ["No", "Yes"]
                if st.session_state.get("sim_OnlineSecurity") not in opts:
                    st.session_state["sim_OnlineSecurity"] = "No"
                if st.session_state.get("sim_TechSupport") not in opts:
                    st.session_state["sim_TechSupport"] = "No"
                if st.session_state.get("sim_StreamingTV") not in opts:
                    st.session_state["sim_StreamingTV"] = "No"

                online_security = st.selectbox(
                    "Онлайн-безпека (OnlineSecurity)",
                    options=opts,
                    format_func=lambda k: YES_NO_UA[k],
                    key="sim_OnlineSecurity",
                )
                tech_support = st.selectbox(
                    "Технічна підтримка (TechSupport)",
                    options=opts,
                    format_func=lambda k: YES_NO_UA[k],
                    key="sim_TechSupport",
                )
                streaming_tv = st.selectbox(
                    "Стримінг ТБ (StreamingTV)",
                    options=opts,
                    format_func=lambda k: YES_NO_UA[k],
                    key="sim_StreamingTV",
                )
                with st.expander("Інші послуги (за замовчуванням)", expanded=False):
                    for sk in ("sim_OnlineBackup", "sim_DeviceProtection", "sim_StreamingMovies"):
                        if st.session_state.get(sk) not in opts:
                            st.session_state[sk] = "No"
                    online_backup = st.selectbox(
                        "Хмарне резервування",
                        options=opts,
                        format_func=lambda k: YES_NO_UA[k],
                        key="sim_OnlineBackup",
                    )
                    device_protection = st.selectbox(
                        "Захист пристроїв",
                        options=opts,
                        format_func=lambda k: YES_NO_UA[k],
                        key="sim_DeviceProtection",
                    )
                    streaming_movies = st.selectbox(
                        "Стримінг фільмів",
                        options=opts,
                        format_func=lambda k: YES_NO_UA[k],
                        key="sim_StreamingMovies",
                    )

            with st.expander("Телефонія (за замовчуванням)", expanded=False):
                phone_service = st.selectbox(
                    "Телефонний зв'язок",
                    options=["Yes", "No"],
                    format_func=lambda k: YES_NO_UA[k],
                    key="sim_PhoneService",
                )
                if phone_service == "No":
                    multiple_lines = "No phone service"
                    st.caption("Кілька ліній недоступні без телефонного зв'язку.")
                else:
                    if st.session_state.get("sim_MultipleLines") not in ("No", "Yes"):
                        st.session_state["sim_MultipleLines"] = "No"
                    multiple_lines = st.selectbox(
                        "Кілька ліній зв'язку",
                        options=["No", "Yes"],
                        format_func=lambda k: YES_NO_UA[k],
                        key="sim_MultipleLines",
                    )

        profile = {
            "tenure": int(tenure),
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
        }

        res = predict_and_explain(profile, bundle)
        prob_lr = res["prob_lr"]
        prob_rf = res["prob_rf"]
        risk_lr = prob_lr >= threshold
        risk_rf = prob_rf >= threshold

        st.divider()
        st.markdown("#### Прогноз у реальному часі")
        k1, k2 = st.columns(2)
        with k1:
            cls_lr = "risk" if risk_lr else ""
            badge_lr = (
                "<span class='badge-risk'>ВИСОКИЙ РИЗИК / ВІДТІК</span>"
                if risk_lr
                else "<span class='badge-safe'>КЛІЄНТ ЗАЛИШАЄТЬСЯ</span>"
            )
            st.markdown(
                f"""
                <div class="kpi-box {cls_lr}">
                  <div class="kpi-title">Логістична регресія (поріг τ = {threshold:.2f})</div>
                  <div class="kpi-val" style="color:{COL_RISK if risk_lr else COL_NAVY};">{prob_lr:.1%}</div>
                  {badge_lr}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            cls_rf = "risk" if risk_rf else "rf"
            badge_rf = (
                "<span class='badge-risk'>ВИСОКИЙ РИЗИК / ВІДТІК</span>"
                if risk_rf
                else "<span class='badge-safe'>КЛІЄНТ ЗАЛИШАЄТЬСЯ</span>"
            )
            st.markdown(
                f"""
                <div class="kpi-box {cls_rf}">
                  <div class="kpi-title">Random Forest (поріг τ = {threshold:.2f})</div>
                  <div class="kpi-val" style="color:{COL_RISK if risk_rf else COL_RF};">{prob_rf:.1%}</div>
                  {badge_rf}
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Live SHAP explanation + business recommendations
        shap_col, rec_col = st.columns([1.65, 1.0])
        with shap_col:
            model_choice = st.radio(
                "Модель для локального SHAP-пояснення:",
                options=["Random Forest (TreeSHAP)", "Логістична регресія (LinearSHAP)"],
                horizontal=True,
            )
            if model_choice.startswith("Random Forest"):
                fig_shap = make_local_shap_figure(
                    res["shap_rf"], res["feature_names"], "rf", prob_rf, res["base_rf"], top_n=8
                )
            else:
                fig_shap = make_local_shap_figure(
                    res["shap_lr"], res["feature_names"], "lr", prob_lr, res["base_lr"], top_n=8
                )
            st.pyplot(fig_shap, use_container_width=True)
            plt.close(fig_shap)

        with rec_col:
            st.markdown("**💡 Автоматичні рекомендації щодо утримання**")
            avg_prob = 0.5 * (prob_lr + prob_rf)
            recs = build_recommendations(profile, avg_prob, threshold)
            for level, text in recs:
                cls = "high" if level == "high" else ""
                st.markdown(f"<div class='rec-card {cls}'>{text}</div>", unsafe_allow_html=True)

            st.caption(
                "Червоні стовпці на SHAP-графіку підвищують ризик відтоку саме для цього профілю; "
                "сині (LogReg) або зелені (RF) — знижують ризик."
            )

    # =======================================================================
    # TAB 2: Model Comparison
    # =======================================================================
    with tab_comp:
        st.markdown("#### Порівняння моделей на відкладеній тестовій вибірці (Baseline vs LogReg vs RF)")
        d_mf = tm["dummy_most_frequent"]
        d_st = tm["dummy_stratified"]
        gains = mod["gains_vs_dummy_stratified"]
        lr_f1 = tm["logistic_regression"]["f1_optimal"]
        lr_biz = tm["logistic_regression"]["business_optimal"]
        rf_f1 = tm["random_forest"]["f1_optimal"]
        rf_biz = tm["random_forest"]["business_optimal"]

        comp_df = pd.DataFrame(
            [
                {
                    "Модель": "Dummy (Most-Frequent)",
                    "Поріг τ": 0.50,
                    "ROC-AUC": d_mf["roc_auc"],
                    "Δ ROC-AUC": round(d_mf["roc_auc"] - d_st["roc_auc"], 4),
                    "PR-AUC": d_mf["pr_auc"],
                    "Δ PR-AUC": round(d_mf["pr_auc"] - d_st["pr_auc"], 4),
                    "F1 (Churn)": d_mf["f1"],
                    "Recall": d_mf["recall"],
                    "Precision": d_mf["precision"],
                    "Brier Score": d_mf["brier_score"],
                    "Витрати (5FN+FP)": d_mf["business_cost"],
                },
                {
                    "Модель": "Dummy (Stratified) — база",
                    "Поріг τ": 0.50,
                    "ROC-AUC": d_st["roc_auc"],
                    "Δ ROC-AUC": 0.0,
                    "PR-AUC": d_st["pr_auc"],
                    "Δ PR-AUC": 0.0,
                    "F1 (Churn)": d_st["f1"],
                    "Recall": d_st["recall"],
                    "Precision": d_st["precision"],
                    "Brier Score": d_st["brier_score"],
                    "Витрати (5FN+FP)": d_st["business_cost"],
                },
                {
                    "Модель": "Логістична регресія (τ = 0.50)",
                    "Поріг τ": 0.50,
                    "ROC-AUC": tm["logistic_regression"]["default_050"]["roc_auc"],
                    "Δ ROC-AUC": gains["logistic_regression"]["roc_auc_abs_delta"],
                    "PR-AUC": tm["logistic_regression"]["default_050"]["pr_auc"],
                    "Δ PR-AUC": gains["logistic_regression"]["pr_auc_abs_delta"],
                    "F1 (Churn)": tm["logistic_regression"]["default_050"]["f1"],
                    "Recall": tm["logistic_regression"]["default_050"]["recall"],
                    "Precision": tm["logistic_regression"]["default_050"]["precision"],
                    "Brier Score": tm["logistic_regression"]["default_050"]["brier_score"],
                    "Витрати (5FN+FP)": tm["logistic_regression"]["default_050"]["business_cost"],
                },
                {
                    "Модель": "Логістична регресія (τ_F1)",
                    "Поріг τ": lr_f1["threshold"],
                    "ROC-AUC": lr_f1["roc_auc"],
                    "Δ ROC-AUC": gains["logistic_regression"]["roc_auc_abs_delta"],
                    "PR-AUC": lr_f1["pr_auc"],
                    "Δ PR-AUC": gains["logistic_regression"]["pr_auc_abs_delta"],
                    "F1 (Churn)": lr_f1["f1"],
                    "Recall": lr_f1["recall"],
                    "Precision": lr_f1["precision"],
                    "Brier Score": lr_f1["brier_score"],
                    "Витрати (5FN+FP)": lr_f1["business_cost"],
                },
                {
                    "Модель": "Логістична регресія (τ_бізнес 5:1)",
                    "Поріг τ": lr_biz["threshold"],
                    "ROC-AUC": lr_biz["roc_auc"],
                    "Δ ROC-AUC": gains["logistic_regression"]["roc_auc_abs_delta"],
                    "PR-AUC": lr_biz["pr_auc"],
                    "Δ PR-AUC": gains["logistic_regression"]["pr_auc_abs_delta"],
                    "F1 (Churn)": lr_biz["f1"],
                    "Recall": lr_biz["recall"],
                    "Precision": lr_biz["precision"],
                    "Brier Score": lr_biz["brier_score"],
                    "Витрати (5FN+FP)": lr_biz["business_cost"],
                },
                {
                    "Модель": "Random Forest (τ = 0.50)",
                    "Поріг τ": 0.50,
                    "ROC-AUC": tm["random_forest"]["default_050"]["roc_auc"],
                    "Δ ROC-AUC": gains["random_forest"]["roc_auc_abs_delta"],
                    "PR-AUC": tm["random_forest"]["default_050"]["pr_auc"],
                    "Δ PR-AUC": gains["random_forest"]["pr_auc_abs_delta"],
                    "F1 (Churn)": tm["random_forest"]["default_050"]["f1"],
                    "Recall": tm["random_forest"]["default_050"]["recall"],
                    "Precision": tm["random_forest"]["default_050"]["precision"],
                    "Brier Score": tm["random_forest"]["default_050"]["brier_score"],
                    "Витрати (5FN+FP)": tm["random_forest"]["default_050"]["business_cost"],
                },
                {
                    "Модель": "Random Forest (τ_F1)",
                    "Поріг τ": rf_f1["threshold"],
                    "ROC-AUC": rf_f1["roc_auc"],
                    "Δ ROC-AUC": gains["random_forest"]["roc_auc_abs_delta"],
                    "PR-AUC": rf_f1["pr_auc"],
                    "Δ PR-AUC": gains["random_forest"]["pr_auc_abs_delta"],
                    "F1 (Churn)": rf_f1["f1"],
                    "Recall": rf_f1["recall"],
                    "Precision": rf_f1["precision"],
                    "Brier Score": rf_f1["brier_score"],
                    "Витрати (5FN+FP)": rf_f1["business_cost"],
                },
                {
                    "Модель": "Random Forest (τ_бізнес 5:1)",
                    "Поріг τ": rf_biz["threshold"],
                    "ROC-AUC": rf_biz["roc_auc"],
                    "Δ ROC-AUC": gains["random_forest"]["roc_auc_abs_delta"],
                    "PR-AUC": rf_biz["pr_auc"],
                    "Δ PR-AUC": gains["random_forest"]["pr_auc_abs_delta"],
                    "F1 (Churn)": rf_biz["f1"],
                    "Recall": rf_biz["recall"],
                    "Precision": rf_biz["precision"],
                    "Brier Score": rf_biz["brier_score"],
                    "Витрати (5FN+FP)": rf_biz["business_cost"],
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.markdown("#### Парний тест Вілкоксона (LogReg vs Random Forest на 15 сплітах 5×3 CV)")
        wil = mod["wilcoxon_lr_vs_rf"]
        w_roc = wil["roc_auc"]
        w_pr = wil["pr_auc"]
        w_br = wil["brier_score"]
        wc1, wc2, wc3 = st.columns(3)
        wc1.metric(
            "ROC-AUC (p-value)",
            f"{w_roc['p_value']:.4f}",
            "Незначуща різниця" if not w_roc["significant_005"] else "Значуща (p < 0.05)",
            delta_color="off",
        )
        wc2.metric(
            "PR-AUC (p-value)",
            f"{w_pr['p_value']:.4f}",
            "Незначуща різниця" if not w_pr["significant_005"] else "Значуща (p < 0.05)",
            delta_color="off",
        )
        wc3.metric(
            "Brier Score (p-value)",
            f"{w_br['p_value']:.4f}",
            "Паритет калібрування" if not w_br["significant_005"] else "Значуща (p < 0.05)",
            delta_color="off",
        )

        g1, g2 = st.columns(2)
        with g1:
            st.image(str(FIGURES_DIR / "fig_2_2_roc_pr_curves.png"), use_container_width=True)
            st.image(str(FIGURES_DIR / "fig_3_1_cv_stability_boxplot.png"), use_container_width=True)
        with g2:
            st.image(str(FIGURES_DIR / "fig_2_3_calibration_threshold.png"), use_container_width=True)
            st.image(str(FIGURES_DIR / "fig_3_2_confusion_matrices.png"), use_container_width=True)

    # =======================================================================
    # TAB 3: Interpretability Report
    # =======================================================================
    with tab_xai:
        sp = interp["spearman_cross_model"]["shap_lr_vs_rf"]
        xc1, xc2, xc3 = st.columns(3)
        xc1.metric("Кореляція рангів Спірмена (ρ)", f"{sp['rho']:.4f}", f"p = {sp['p_value']:.4f}", delta_color="off")
        xc2.metric("Топ-1 фактор ризику (LogReg OR)", f"{interp['logreg_top_risk'][0]['odds_ratio']:.2f}", interp["logreg_top_risk"][0]["feature_ua"], delta_color="off")
        xc3.metric("Топ-1 ознака (RF TreeSHAP)", f"{interp['rf_top_shap'][0]['rf_shap_pct']:.1f}%", interp["rf_top_shap"][0]["feature_ua"], delta_color="off")

        xai_view = st.radio(
            "Розділ глобального аналізу:",
            [
                "Усі графіки",
                "Odds Ratios (LogReg)",
                "MDI vs Permutation (RF)",
                "TreeSHAP Beeswarm (RF)",
                "Кросс-модельне узгодження та PDP",
            ],
            horizontal=True,
        )
        if xai_view in ("Усі графіки", "Odds Ratios (LogReg)"):
            st.markdown("##### Odds Ratios логістичної регресії (95% бутстреп-ДІ)")
            st.image(str(FIGURES_DIR / "fig_2_4_logreg_odds_ratios.png"), use_container_width=True)
        if xai_view in ("Усі графіки", "MDI vs Permutation (RF)"):
            st.markdown("##### Порівняння MDI та Permutation Importance (Random Forest)")
            st.image(str(FIGURES_DIR / "fig_2_5_rf_mdi_vs_perm.png"), use_container_width=True)
        if xai_view in ("Усі графіки", "TreeSHAP Beeswarm (RF)"):
            st.markdown("##### TreeSHAP Beeswarm та середня важливість ознак")
            st.image(str(FIGURES_DIR / "fig_2_6_shap_beeswarm_rf.png"), use_container_width=True)
        if xai_view in ("Усі графіки", "Кросс-модельне узгодження та PDP"):
            st.markdown("##### Кросс-модельне порівняння важливості (Спірмен ρ) та нелінійні графіки PDP / ICE")
            st.image(str(FIGURES_DIR / "fig_2_7_cross_model_importance.png"), use_container_width=True)

        st.divider()
        st.markdown("#### Локальний розбір помилок (Error Analysis: TP, FN, FP)")
        st.image(str(FIGURES_DIR / "fig_3_3_error_analysis_shap.png"), use_container_width=True)
        if (TABLES_DIR / "error_analysis_cases.csv").exists():
            st.dataframe(pd.read_csv(TABLES_DIR / "error_analysis_cases.csv"), use_container_width=True, hide_index=True)

    # =======================================================================
    # TAB 4: Data & EDA
    # =======================================================================
    with tab_eda:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Кількість клієнтів", f"{data_meta['n_rows_clean']:,}".replace(",", " "))
        e2.metric("Вихідних ознак", str(data_meta["n_features_total"]), f"{data_meta['n_numeric_features']} числ. + {data_meta['n_categorical_features']} кат.", delta_color="off")
        e3.metric("Закодованих ознак (OHE)", str(mod["split"]["n_encoded_features"]))
        e4.metric("Частка відтоку", f"{data_meta['churn_rate_pct']:.2f}%", f"{data_meta['n_churn']:,} клієнтів".replace(",", " "), delta_color="off")

        st.image(str(FIGURES_DIR / "fig_1_1_class_balance_eda.png"), use_container_width=True)

        st.markdown("#### Інтерактивний перегляд датасету (перші 200 відфільтрованих рядків)")
        f1, f2, f3 = st.columns(3)
        with f1:
            sel_contracts = st.multiselect(
                "Тип контракту",
                options=sorted(df_clean["Contract"].unique().tolist()),
                default=sorted(df_clean["Contract"].unique().tolist()),
                format_func=lambda k: CONTRACT_LABELS_UA.get(k, k),
            )
        with f2:
            sel_internet = st.multiselect(
                "Тип інтернету",
                options=sorted(df_clean["InternetService"].unique().tolist()),
                default=sorted(df_clean["InternetService"].unique().tolist()),
                format_func=lambda k: INTERNET_LABELS_UA.get(k, k),
            )
        with f3:
            sel_churn = st.multiselect(
                "Фактичний статус (Churn)",
                options=[0, 1],
                default=[0, 1],
                format_func=lambda k: "Відтік (1)" if k == 1 else "Залишився (0)",
            )

        filtered = df_clean[
            df_clean["Contract"].isin(sel_contracts)
            & df_clean["InternetService"].isin(sel_internet)
            & df_clean["Churn"].isin(sel_churn)
        ]
        st.caption(f"Знайдено записів: **{len(filtered):,}** (показано перші {min(200, len(filtered))})".replace(",", " "))
        st.dataframe(filtered.head(200), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
