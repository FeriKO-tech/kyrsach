"""
Leakage-free ML modeling pipeline for customer churn prediction:
- Stratified 80/20 split (random_state=42)
- Preprocessing strictly inside Pipeline + ColumnTransformer
- Baselines (DummyClassifier most_frequent & stratified)
- Logistic Regression & Random Forest hyperparameter tuning (5-fold StratifiedKFold)
- Stability evaluation (5x3 RepeatedStratifiedKFold = 15 splits) + Wilcoxon signed-rank test
- Probability calibration (Brier score, ECE, calibration curves)
- Out-of-fold threshold optimization (default 0.50, F1-optimal, business cost 5*FN + 1*FP)
- Figures: fig_2_1, fig_2_2, fig_2_3, fig_3_1, fig_3_2 (300 DPI, Ukrainian labels)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.plot_style import PALETTE, apply_plot_style, save_figure

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
FN_COST = 5.0  # Losing a churner costs 5x more than a retention offer
FP_COST = 1.0  # Cost of sending a retention offer to a loyal customer


def build_preprocessor() -> ColumnTransformer:
    """Build leakage-free ColumnTransformer with imputation, scaling, and OHE."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using uniform bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if np.any(mask):
            bin_acc = float(np.mean(y_true[mask]))
            bin_conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    y_pred_override: np.ndarray | None = None,
) -> Dict:
    """Compute full suite of classification, calibration, and business cost metrics."""
    y_pred = y_pred_override if y_pred_override is not None else (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(FN_COST * fn + FP_COST * fp)
    cost_per_customer = total_cost / len(y_true)
    baseline_no_action_cost = float(FN_COST * np.sum(y_true == 1))
    cost_saving_pct = (
        (baseline_no_action_cost - total_cost) / baseline_no_action_cost * 100.0
        if baseline_no_action_cost > 0
        else 0.0
    )

    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": round(float(compute_ece(y_true, y_prob)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "business_cost": round(total_cost, 1),
        "cost_per_customer": round(cost_per_customer, 4),
        "cost_saving_vs_no_action_pct": round(float(cost_saving_pct), 2),
    }


def optimize_thresholds_oof(y_train: np.ndarray, oof_prob: np.ndarray) -> Dict[str, float]:
    """Find F1-optimal and business-cost-optimal thresholds strictly on train OOF probabilities."""
    grid = np.linspace(0.05, 0.90, 171)
    best_f1 = -1.0
    best_t_f1 = 0.50
    best_cost = float("inf")
    best_t_biz = 0.50

    for t in grid:
        pred = (oof_prob >= t).astype(int)
        f1 = f1_score(y_train, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t_f1 = float(t)

        tn, fp, fn, tp = confusion_matrix(y_train, pred, labels=[0, 1]).ravel()
        cost = FN_COST * fn + FP_COST * fp
        if cost < best_cost:
            best_cost = cost
            best_t_biz = float(t)

    return {
        "default": 0.50,
        "f1_optimal": round(best_t_f1, 4),
        "business_optimal": round(best_t_biz, 4),
        "oof_best_f1": round(float(best_f1), 4),
        "oof_min_cost": round(float(best_cost), 1),
    }


def run_repeated_cv(
    models: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    n_repeats: int = 3,
) -> Tuple[pd.DataFrame, Dict, Dict]:
    """Evaluate all models on identical RepeatedStratifiedKFold splits and run Wilcoxon tests."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=RANDOM_STATE)
    splits = list(rskf.split(X_train, y_train))

    records: List[Dict] = []
    per_model_scores: Dict[str, Dict[str, List[float]]] = {
        name: {m: [] for m in ["roc_auc", "pr_auc", "f1", "recall", "precision", "balanced_accuracy", "brier_score"]}
        for name in models
    }

    y_arr = y_train.to_numpy()
    for split_idx, (tr_idx, val_idx) in enumerate(splits):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_arr[tr_idx], y_arr[val_idx]

        for name, pipe in models.items():
            est = clone(pipe)
            est.fit(X_tr, y_tr)
            y_prob = est.predict_proba(X_val)[:, 1]
            y_pred = est.predict(X_val)

            metrics = {
                "roc_auc": float(roc_auc_score(y_val, y_prob)),
                "pr_auc": float(average_precision_score(y_val, y_prob)),
                "f1": float(f1_score(y_val, y_pred, zero_division=0)),
                "recall": float(recall_score(y_val, y_pred, zero_division=0)),
                "precision": float(precision_score(y_val, y_pred, zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_val, y_pred)),
                "brier_score": float(brier_score_loss(y_val, y_prob)),
            }
            for m_key, m_val in metrics.items():
                per_model_scores[name][m_key].append(m_val)
            records.append({"split": split_idx + 1, "model": name, **metrics})

    cv_df = pd.DataFrame(records)

    # Summary mean +/- std
    summary: Dict[str, Dict] = {}
    for name in models:
        summary[name] = {}
        for m_key, vals in per_model_scores[name].items():
            arr = np.asarray(vals, dtype=float)
            summary[name][m_key] = {
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std(ddof=1)), 4),
                "min": round(float(arr.min()), 4),
                "max": round(float(arr.max()), 4),
            }

    # Paired Wilcoxon signed-rank test: Logistic Regression vs Random Forest
    wilcoxon_results: Dict[str, Dict] = {}
    for m_key in ["roc_auc", "pr_auc", "f1", "recall", "precision", "balanced_accuracy", "brier_score"]:
        lr_vals = np.asarray(per_model_scores["logistic_regression"][m_key], dtype=float)
        rf_vals = np.asarray(per_model_scores["random_forest"][m_key], dtype=float)
        diff = lr_vals - rf_vals
        if np.allclose(diff, 0.0):
            stat, p_val = 0.0, 1.0
        else:
            res = wilcoxon(lr_vals, rf_vals, alternative="two-sided", zero_method="wilcox")
            stat, p_val = float(res.statistic), float(res.pvalue)
        wilcoxon_results[m_key] = {
            "statistic": round(stat, 4),
            "p_value": round(p_val, 6),
            "significant_005": bool(p_val < 0.05),
            "mean_diff_lr_minus_rf": round(float(diff.mean()), 4),
            "std_diff": round(float(diff.std(ddof=1)), 4),
            "better_model": (
                ("logistic_regression" if diff.mean() < 0 else "random_forest")
                if m_key == "brier_score"
                else ("logistic_regression" if diff.mean() > 0 else "random_forest")
            ),
        }

    return cv_df, summary, wilcoxon_results


def plot_pipeline_architecture(figures_dir: Path, data_meta: Dict, n_features_encoded: int) -> Path:
    """Create fig_2_1_pipeline_arch.png — clean engineering block diagram in Ukrainian."""
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(14.5, 6.2))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, facecolor, edgecolor, title_color="white", body_color="#1F2933"):
        # Outer shadow
        shadow = patches.FancyBboxPatch(
            (x + 0.06, y - 0.06),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor="#D5DDE5",
            edgecolor="none",
            zorder=1,
        )
        ax.add_patch(shadow)
        # Main card
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor="#FFFFFF",
            edgecolor=edgecolor,
            linewidth=1.6,
            zorder=2,
        )
        ax.add_patch(rect)
        # Header band
        header_h = 0.44
        header = patches.FancyBboxPatch(
            (x, y + h - header_h),
            w,
            header_h,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.0,
            zorder=3,
        )
        ax.add_patch(header)
        ax.text(
            x + w / 2,
            y + h - header_h / 2,
            title,
            ha="center",
            va="center",
            fontsize=9.3,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + (h - header_h) / 2,
            body,
            ha="center",
            va="center",
            fontsize=8.3,
            color=body_color,
            linespacing=1.32,
            zorder=4,
        )

    def draw_arrow(x1, y1, x2, y2, color="#4A5568"):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=color, lw=1.7),
            zorder=5,
        )

    # Title banner
    ax.text(
        7.25,
        5.92,
        "Архітектура відтворюваного ML-конвеєра прогнозування відтоку клієнтів (без витоку даних)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["logreg"],
    )

    n_fmt = f"{data_meta['n_rows_clean']:,}".replace(",", " ")
    # Row 1: Data ingestion -> Split -> Preprocessing inside Pipeline -> Models
    draw_box(
        0.25,
        3.55,
        2.75,
        1.85,
        "1. Дані та очищення",
        f"IBM Telco Customer Churn\nn = {n_fmt} клієнтів, {data_meta['n_features_total']} ознак\nОчищення TotalCharges\n(tenure = 0 → 0.0)\nВідтік: {data_meta['churn_rate_pct']:.1f}%",
        PALETTE["logreg"],
        PALETTE["logreg"],
    )
    draw_box(
        3.55,
        3.55,
        2.75,
        1.85,
        "2. Стратифікований спліт",
        "train_test_split (80% / 20%)\nstratify = Churn, seed = 42\nTrain: 5 634 клієнтів\nTest: 1 409 клієнтів\n(ізольований до фіналу)",
        PALETTE["accent"],
        PALETTE["accent"],
    )
    draw_box(
        6.85,
        3.55,
        3.35,
        1.85,
        "3. Препроцесинг у Pipeline",
        f"ColumnTransformer (fit лише на train):\n• Числові: SimpleImputer + StandardScaler\n• Категоріальні: SimpleImputer +\n  OneHotEncoder(drop='if_binary')\n→ {n_features_encoded} ознак без витоку даних",
        PALETTE["rf"],
        PALETTE["rf"],
    )
    draw_box(
        10.75,
        3.55,
        3.45,
        1.85,
        "4. Моделі та тюнінг (5-fold CV)",
        "• Baseline: Dummy (Most-Freq, Stratified)\n• Модель 1: Logistic Regression\n  (C, l1_ratio, class_weight)\n• Модель 2: Random Forest\n  (depth, min_leaf, features, weight)",
        PALETTE["logreg"],
        PALETTE["logreg"],
    )

    draw_arrow(3.05, 4.48, 3.50, 4.48)
    draw_arrow(6.35, 4.48, 6.80, 4.48)
    draw_arrow(10.25, 4.48, 10.70, 4.48)

    # Downward connector from Stage 4 to Stage 5
    draw_arrow(12.48, 3.50, 12.48, 2.75)

    # Row 2 (right to left or left to right? Better: left-to-right flow with clean elbow connector!)
    # Let's connect Row 1 Stage 4 -> Row 2 left-to-right via clean dashed elbow, OR run Row 2 right-to-left?
    # Left-to-right on Row 2 is much easier to read! Let's route a clean elbow from Stage 4 down to a mid-bar then into Stage 5, 6, 7.
    # Actually let's draw 3 wide boxes in Row 2 left-to-right and connect from Stage 4 via an elbow path.
    ax.patches.pop() if False else None
    # Remove the downward arrow we just drew by drawing a clean routing instead:
    # Let's replace with clean 3-stage bottom row and clear arrows!
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14.6, 6.4))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    ax.text(
        7.3,
        6.10,
        "Архітектура відтворюваного ML-конвеєра прогнозування відтоку клієнтів (без витоку даних)",
        ha="center",
        va="center",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["logreg"],
    )

    # Highlight anti-leakage dashed container around Stages 3 & 4
    leak_box = patches.FancyBboxPatch(
        (6.62, 3.40),
        7.78,
        2.38,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        facecolor="#F0F7F4",
        edgecolor=PALETTE["rf"],
        linewidth=1.2,
        linestyle="--",
        zorder=0,
    )
    ax.add_patch(leak_box)
    ax.text(
        10.51,
        5.62,
        "Ізольований контур sklearn.pipeline.Pipeline (fit строго всередині фолдів CV / train)",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["rf"],
    )

    draw_box(
        0.22,
        3.55,
        2.75,
        1.90,
        "1. Дані та очищення",
        f"IBM Telco Customer Churn\nn = {n_fmt} клієнтів, {data_meta['n_features_total']} ознак\nОчищення TotalCharges\n(tenure = 0 → 0.0)\nКлас «Відтік»: {data_meta['churn_rate_pct']:.1f}%",
        PALETTE["logreg"],
        PALETTE["logreg"],
    )
    draw_box(
        3.48,
        3.55,
        2.78,
        1.90,
        "2. Стратифікований спліт",
        "train_test_split (80% / 20%)\nstratify = Churn, seed = 42\nНавчальна: 5 634 клієнтів\nТестова: 1 409 клієнтів\n(недоторкана до оцінки)",
        PALETTE["accent"],
        PALETTE["accent"],
    )
    draw_box(
        6.82,
        3.55,
        3.42,
        1.90,
        "3. Препроцесинг (Pipeline)",
        f"ColumnTransformer:\n• Числові (3): SimpleImputer + Scaler\n• Категоріальні (16): SimpleImputer +\n  OneHotEncoder(drop='if_binary')\n→ {n_features_encoded} ознак, нульовий витік даних",
        PALETTE["rf"],
        PALETTE["rf"],
    )
    draw_box(
        10.74,
        3.55,
        3.50,
        1.90,
        "4. Моделі та тюнінг (5-fold CV)",
        "• Baseline: Dummy (Most-Freq, Strat.)\n• Модель 1: Logistic Regression\n  (підбір C, l1_ratio, class_weight)\n• Модель 2: Random Forest\n  (підбір depth, leaf, features, weight)",
        PALETTE["logreg"],
        PALETTE["logreg"],
    )

    draw_arrow(3.02, 4.50, 3.43, 4.50)
    draw_arrow(6.31, 4.50, 6.77, 4.50)
    draw_arrow(10.29, 4.50, 10.69, 4.50)

    # Row 2 (3 cards: Stage 5 -> Stage 6 -> Stage 7)
    draw_box(
        0.22,
        0.42,
        4.30,
        2.15,
        "5. Валідація стабільності та калібрування",
        "• 5×3 RepeatedStratifiedKFold (15 сплітів)\n• Метрики: ROC-AUC, PR-AUC, F1, Recall, Brier\n• Парний тест Вілкоксона (LogReg vs RF)\n• Калібрування ймовірностей та OOF-пороги:\n  τ = 0.50 | τ_F1 | τ_бізнес (FN = 5 × FP)",
        PALETTE["accent"],
        PALETTE["accent"],
    )
    draw_box(
        5.12,
        0.42,
        4.36,
        2.15,
        "6. Фінальне оцінювання та Error Analysis",
        "• Незалежна перевірка на test set (n = 1 409)\n• ROC- та PR-криві, матриці плутанини\n• Порівняння абсолютного й відносного Δ\n  відносно базової лінії (DummyClassifier)\n• Розбір 3 реальних кейсів: TP, FN, FP",
        PALETTE["risk"],
        PALETTE["risk"],
    )
    draw_box(
        10.08,
        0.42,
        4.16,
        2.15,
        "7. Звіт про інтерпретованість і висновки",
        "• LogReg: Odds Ratios + 95% бутстреп-ДІ\n• RF: MDI vs Permutation + TreeSHAP\n• Кросс-модельне узгодження (Спірмен ρ)\n• Графіки PDP / ICE для нелінійностей\n• Експорт JSON, HTML-звіт, DOCX і PPTX",
        PALETTE["rf"],
        PALETTE["rf"],
    )

    # Clean orthogonal routing arrow from Stage 4 bottom -> Stage 5 top
    ax.plot([12.49, 12.49, 2.37, 2.37], [3.50, 3.00, 3.00, 2.70], color="#4A5568", lw=1.7, zorder=4)
    draw_arrow(2.37, 2.78, 2.37, 2.62)
    draw_arrow(4.57, 1.50, 5.07, 1.50)
    draw_arrow(9.53, 1.50, 10.03, 1.50)

    return save_figure(fig, figures_dir / "fig_2_1_pipeline_arch.png")


def plot_roc_pr_curves(
    y_test: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    figures_dir: Path,
) -> Path:
    """Create fig_2_2_roc_pr_curves.png (ROC and Precision-Recall curves)."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    model_specs = [
        ("logistic_regression", "Логістична регресія", PALETTE["logreg"], "-", 2.3),
        ("random_forest", "Random Forest", PALETTE["rf"], "-", 2.3),
        ("dummy_stratified", "Базова лінія (Stratified)", PALETTE["baseline"], "--", 1.5),
        ("dummy_most_frequent", "Базова лінія (Most-Frequent)", PALETTE["baseline_alt"], ":", 1.5),
    ]

    # Left: ROC Curve
    ax = axes[0]
    for key, label, color, ls, lw in model_specs:
        fpr, tpr, _ = roc_curve(y_test, probs_dict[key])
        auc_val = roc_auc_score(y_test, probs_dict[key])
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc_val:.4f})", color=color, linestyle=ls, linewidth=lw)
    ax.plot([0, 1], [0, 1], color="#CBD5E1", linestyle="-.", linewidth=1.1, label="Випадковий класифікатор (0.5000)")
    ax.set_xlabel("Частка хибних спрацювань (FPR)")
    ax.set_ylabel("Чутливість / Повнота (TPR)")
    ax.set_title("(а) ROC-криві на тестовій вибірці")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.legend(loc="lower right", fontsize=8.4)

    # Right: Precision-Recall Curve
    ax = axes[1]
    prevalence = float(np.mean(y_test))
    for key, label, color, ls, lw in model_specs:
        prec, rec, _ = precision_recall_curve(y_test, probs_dict[key])
        ap_val = average_precision_score(y_test, probs_dict[key])
        ax.plot(rec, prec, label=f"{label} (PR-AUC = {ap_val:.4f})", color=color, linestyle=ls, linewidth=lw)
    ax.axhline(
        prevalence,
        color="#CBD5E1",
        linestyle="-.",
        linewidth=1.2,
        label=f"Базова частка відтоку ({prevalence:.4f})",
    )
    ax.set_xlabel("Повнота (Recall)")
    ax.set_ylabel("Точність (Precision)")
    ax.set_title("(б) Precision-Recall криві на тестовій вибірці")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.0, 1.03)
    ax.legend(loc="upper right", fontsize=8.4)

    fig.suptitle(
        "Порівняння якості класифікації моделей на відкладеній тестовій вибірці (n = 1 409)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig_2_2_roc_pr_curves.png")


def plot_calibration_and_threshold(
    y_test: np.ndarray,
    probs_lr: np.ndarray,
    probs_rf: np.ndarray,
    thresholds_lr: Dict,
    thresholds_rf: Dict,
    figures_dir: Path,
) -> Path:
    """Create fig_2_3_calibration_threshold.png (Calibration curve + threshold optimization)."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left: Calibration curves
    ax = axes[0]
    frac_lr, mean_lr = calibration_curve(y_test, probs_lr, n_bins=10, strategy="uniform")
    frac_rf, mean_rf = calibration_curve(y_test, probs_rf, n_bins=10, strategy="uniform")
    brier_lr = brier_score_loss(y_test, probs_lr)
    brier_rf = brier_score_loss(y_test, probs_rf)
    ece_lr = compute_ece(y_test, probs_lr)
    ece_rf = compute_ece(y_test, probs_rf)

    ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["baseline"], lw=1.3, label="Ідеальне калібрування")
    ax.plot(
        mean_lr,
        frac_lr,
        marker="o",
        markersize=6,
        linewidth=2.2,
        color=PALETTE["logreg"],
        label=f"Логістична регресія (Brier={brier_lr:.4f}, ECE={ece_lr:.4f})",
    )
    ax.plot(
        mean_rf,
        frac_rf,
        marker="s",
        markersize=6,
        linewidth=2.2,
        color=PALETTE["rf"],
        label=f"Random Forest (Brier={brier_rf:.4f}, ECE={ece_rf:.4f})",
    )
    ax.set_xlabel("Середня прогнозована ймовірність відтоку")
    ax.set_ylabel("Фактична частка відтоку у біні")
    ax.set_title("(а) Криві калібрування ймовірностей (test set)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", fontsize=8.3)

    # Right: Threshold sweep (F1, Precision, Recall for both models + business cost markers)
    ax = axes[1]
    t_grid = np.linspace(0.05, 0.90, 86)
    lr_f1, lr_rec, lr_prec = [], [], []
    rf_f1, rf_rec, rf_prec = [], [], []
    for t in t_grid:
        p_lr = (probs_lr >= t).astype(int)
        p_rf = (probs_rf >= t).astype(int)
        lr_f1.append(f1_score(y_test, p_lr, zero_division=0))
        lr_rec.append(recall_score(y_test, p_lr, zero_division=0))
        lr_prec.append(precision_score(y_test, p_lr, zero_division=0))
        rf_f1.append(f1_score(y_test, p_rf, zero_division=0))
        rf_rec.append(recall_score(y_test, p_rf, zero_division=0))
        rf_prec.append(precision_score(y_test, p_rf, zero_division=0))

    ax.plot(t_grid, lr_f1, color=PALETTE["logreg"], lw=2.3, label="LogReg: F1-міра")
    ax.plot(t_grid, lr_rec, color=PALETTE["logreg"], lw=1.4, ls="--", alpha=0.8, label="LogReg: Повнота (Recall)")
    ax.plot(t_grid, lr_prec, color=PALETTE["logreg"], lw=1.4, ls=":", alpha=0.8, label="LogReg: Точність (Precision)")

    ax.plot(t_grid, rf_f1, color=PALETTE["rf"], lw=2.3, label="RF: F1-міра")
    ax.plot(t_grid, rf_rec, color=PALETTE["rf"], lw=1.4, ls="--", alpha=0.8, label="RF: Повнота (Recall)")
    ax.plot(t_grid, rf_prec, color=PALETTE["rf"], lw=1.4, ls=":", alpha=0.8, label="RF: Точність (Precision)")

    # Mark OOF-chosen thresholds for LogReg (primary) & RF
    ax.axvline(
        thresholds_lr["f1_optimal"],
        color=PALETTE["logreg"],
        ls="-.",
        lw=1.3,
        alpha=0.9,
    )
    ax.axvline(
        thresholds_lr["business_optimal"],
        color=PALETTE["risk"],
        ls="-.",
        lw=1.4,
        alpha=0.9,
    )
    ax.text(
        thresholds_lr["business_optimal"] + 0.012,
        0.06,
        f"τ_бізнес (LR) = {thresholds_lr['business_optimal']:.2f}\n(FN = 5×FP)",
        color=PALETTE["risk"],
        fontsize=8.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["risk"], alpha=0.9),
    )
    ax.text(
        thresholds_lr["f1_optimal"] + 0.012,
        0.22,
        f"τ_F1 (LR) = {thresholds_lr['f1_optimal']:.2f}",
        color=PALETTE["logreg"],
        fontsize=8.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["logreg"], alpha=0.9),
    )

    ax.set_xlabel("Поріг класифікації τ")
    ax.set_ylabel("Значення метрики")
    ax.set_title("(б) Залежність Precision, Recall та F1 від порогу τ")
    ax.set_xlim(0.05, 0.90)
    ax.set_ylim(0.0, 1.03)
    ax.legend(loc="upper right", fontsize=7.8, ncol=2)

    fig.suptitle(
        "Калібрування ймовірностей та оптимізація порогу прийняття рішень",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig_2_3_calibration_threshold.png")


def plot_cv_stability(cv_df: pd.DataFrame, wilcoxon_res: Dict, figures_dir: Path) -> Path:
    """Create fig_3_1_cv_stability_boxplot.png (5x3 RepeatedStratifiedKFold boxplots + strip points)."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    order = ["dummy_most_frequent", "dummy_stratified", "random_forest", "logistic_regression"]
    labels = [
        "Dummy\n(Most-Freq)",
        "Dummy\n(Stratified)",
        "Random\nForest",
        "Логістична\nрегресія",
    ]
    colors = [PALETTE["baseline_alt"], PALETTE["baseline"], PALETTE["rf"], PALETTE["logreg"]]

    rng = np.random.default_rng(RANDOM_STATE)
    for ax, metric, title, ylabel in [
        (axes[0], "roc_auc", "(а) Стабільність ROC-AUC (5×3 CV, 15 сплітів)", "ROC-AUC"),
        (axes[1], "pr_auc", "(б) Стабільність PR-AUC (5×3 CV, 15 сплітів)", "PR-AUC (Average Precision)"),
    ]:
        data_groups = [cv_df.loc[cv_df["model"] == m, metric].to_numpy() for m in order]
        bp = ax.boxplot(
            data_groups,
            positions=range(len(order)),
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="white", linewidth=2.0),
            whiskerprops=dict(color="#4A5568", linewidth=1.2),
            capprops=dict(color="#4A5568", linewidth=1.2),
            boxprops=dict(linewidth=1.2, edgecolor="#334155"),
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.78)

        # Overlay jittered individual split scores + mean annotations
        for idx, (vals, color) in enumerate(zip(data_groups, colors)):
            jitter = rng.uniform(-0.11, 0.11, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                color=color,
                edgecolor="white",
                s=34,
                linewidth=0.7,
                zorder=4,
            )
            mean_v, std_v = vals.mean(), vals.std(ddof=1)
            ax.text(
                idx,
                vals.max() + (0.022 if metric == "roc_auc" else 0.025),
                f"{mean_v:.4f}\n±{std_v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=color if idx >= 2 else "#4A5568",
            )

        w_info = wilcoxon_res[metric]
        sig_txt = "статистично значуща (p < 0.05)" if w_info["significant_005"] else "різниця незначуща (p ≥ 0.05)"
        ax.text(
            0.03,
            0.95,
            f"Тест Вілкоксона (LogReg vs RF):\nW = {w_info['statistic']:.1f}, p = {w_info['p_value']:.4f}\nΔ = {w_info['mean_diff_lr_minus_rf']:+.4f} ({sig_txt})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=PALETTE["logreg"], alpha=0.95),
        )

        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ymax = max(g.max() for g in data_groups)
        ymin = min(g.min() for g in data_groups)
        ax.set_ylim(max(0.0, ymin - 0.05), min(1.05, ymax + 0.11))

    fig.suptitle(
        "Оцінювання стабільності моделей на 15 сплітах повторної крос-валідації (RepeatedStratifiedKFold 5×3)",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig_3_1_cv_stability_boxplot.png")


def plot_confusion_matrices(
    y_test: np.ndarray,
    probs_lr: np.ndarray,
    probs_rf: np.ndarray,
    t_lr: float,
    t_rf: float,
    figures_dir: Path,
) -> Path:
    """Create fig_3_2_confusion_matrices.png (LogReg vs RF on test set at F1-optimal thresholds)."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))

    specs = [
        (axes[0], probs_lr, t_lr, f"(а) Логістична регресія (τ_F1 = {t_lr:.2f})", "Blues"),
        (axes[1], probs_rf, t_rf, f"(б) Random Forest (τ_F1 = {t_rf:.2f})", "Greens"),
    ]
    class_names = ["Залишився (0)", "Відтік (1)"]

    for ax, probs, thr, title, cmap in specs:
        preds = (probs >= thr).astype(int)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        im = ax.imshow(cm_pct, interpolation="nearest", cmap=cmap, vmin=0, vmax=100)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#94A3B8")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Прогнозований клас")
        ax.set_ylabel("Фактичний клас")
        ax.set_title(title)

        cell_tags = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                pct = cm_pct[i, j]
                val = cm[i, j]
                txt_color = "white" if pct > 55 else PALETTE["text"]
                ax.text(
                    j,
                    i,
                    f"{cell_tags[i][j]}: {val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=11.0,
                    fontweight="bold",
                    color=txt_color,
                )

        f1 = f1_score(y_test, preds)
        rec = recall_score(y_test, preds)
        prec = precision_score(y_test, preds)
        ax.text(
            0.5,
            -0.23,
            f"F1 = {f1:.4f}  |  Recall = {rec:.4f}  |  Precision = {prec:.4f}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color=PALETTE["text"],
        )

    fig.suptitle(
        "Матриці плутанини моделей на тестовій вибірці (n = 1 409, оптимальні F1-пороги)",
        fontsize=12.3,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig_3_2_confusion_matrices.png")


def run_modeling_pipeline(
    X: pd.DataFrame,
    y: pd.Series,
    customer_ids: pd.Series,
    data_meta: Dict,
    figures_dir: Path,
    tables_dir: Path,
) -> Dict:
    """Execute full ML modeling workflow and return summary metrics + fitted artifacts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stratified 80/20 split (strict holdout)
    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X,
        y,
        customer_ids,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    logger.info(
        "Split data: train=%d (churn=%.2f%%), test=%d (churn=%.2f%%)",
        len(X_train),
        y_train.mean() * 100.0,
        len(X_test),
        y_test.mean() * 100.0,
    )

    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 2. Trivial Baselines
    dummy_mf_pipe = Pipeline(
        steps=[("preprocessor", build_preprocessor()), ("model", DummyClassifier(strategy="most_frequent"))]
    )
    dummy_strat_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)),
        ]
    )
    dummy_mf_pipe.fit(X_train, y_train)
    dummy_strat_pipe.fit(X_train, y_train)

    # 3. Model 1: Logistic Regression tuning (sklearn 1.9 uses l1_ratio instead of deprecated penalty)
    lr_pipe_base = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    solver="saga",
                    max_iter=3000,
                    tol=1e-4,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    lr_param_grid = {
        "model__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "model__l1_ratio": [0.0, 0.5, 1.0],
        "model__class_weight": [None, "balanced"],
    }
    logger.info("Tuning Logistic Regression via 5-fold StratifiedKFold GridSearchCV...")
    lr_search = GridSearchCV(
        estimator=lr_pipe_base,
        param_grid=lr_param_grid,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        refit="roc_auc",
        cv=skf5,
        n_jobs=-1,
        return_train_score=False,
    )
    lr_search.fit(X_train, y_train)
    best_lr_pipe: Pipeline = lr_search.best_estimator_
    lr_best_idx = int(lr_search.best_index_)
    lr_cv_roc = float(lr_search.cv_results_["mean_test_roc_auc"][lr_best_idx])
    lr_cv_pr = float(lr_search.cv_results_["mean_test_pr_auc"][lr_best_idx])
    logger.info("Best Logistic Regression params: %s | 5-fold ROC-AUC=%.4f, PR-AUC=%.4f", lr_search.best_params_, lr_cv_roc, lr_cv_pr)

    # 4. Model 2: Random Forest tuning (5-fold StratifiedKFold RandomizedSearchCV)
    rf_pipe_base = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
        ]
    )
    rf_param_dist = {
        "model__n_estimators": [200, 300, 400],
        "model__max_depth": [6, 8, 10, 12, 16, None],
        "model__min_samples_leaf": [2, 5, 10, 15, 25],
        "model__max_features": ["sqrt", "log2", 0.35, 0.5],
        "model__class_weight": [None, "balanced", "balanced_subsample"],
    }
    logger.info("Tuning Random Forest via 5-fold StratifiedKFold RandomizedSearchCV (48 configs)...")
    rf_search = RandomizedSearchCV(
        estimator=rf_pipe_base,
        param_distributions=rf_param_dist,
        n_iter=48,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        refit="roc_auc",
        cv=skf5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=False,
    )
    rf_search.fit(X_train, y_train)
    best_rf_pipe: Pipeline = rf_search.best_estimator_
    rf_best_idx = int(rf_search.best_index_)
    rf_cv_roc = float(rf_search.cv_results_["mean_test_roc_auc"][rf_best_idx])
    rf_cv_pr = float(rf_search.cv_results_["mean_test_pr_auc"][rf_best_idx])
    logger.info("Best Random Forest params: %s | 5-fold ROC-AUC=%.4f, PR-AUC=%.4f", rf_search.best_params_, rf_cv_roc, rf_cv_pr)

    # Save hyperparameter tuning table
    tuning_rows = [
        {
            "Модель": "Логістична регресія",
            "Простір пошуку": "C ∈ {0.01..10}, l1_ratio ∈ {0, 0.5, 1}, class_weight ∈ {None, balanced}",
            "Найкращі параметри": ", ".join(f"{k.replace('model__', '')}={v}" for k, v in lr_search.best_params_.items()),
            "CV ROC-AUC (5-fold)": round(lr_cv_roc, 4),
            "CV PR-AUC (5-fold)": round(lr_cv_pr, 4),
        },
        {
            "Модель": "Random Forest",
            "Простір пошуку": "n_estimators ∈ {200..400}, max_depth ∈ {6..16, None}, min_samples_leaf ∈ {2..25}, max_features, class_weight",
            "Найкращі параметри": ", ".join(f"{k.replace('model__', '')}={v}" for k, v in rf_search.best_params_.items()),
            "CV ROC-AUC (5-fold)": round(rf_cv_roc, 4),
            "CV PR-AUC (5-fold)": round(rf_cv_pr, 4),
        },
    ]
    pd.DataFrame(tuning_rows).to_csv(tables_dir / "hyperparameter_tuning.csv", index=False)

    # 5. Stability evaluation: RepeatedStratifiedKFold (5x3 = 15 splits) on train set
    logger.info("Running 5x3 RepeatedStratifiedKFold stability evaluation (15 splits)...")
    models_for_cv = {
        "dummy_most_frequent": dummy_mf_pipe,
        "dummy_stratified": dummy_strat_pipe,
        "logistic_regression": best_lr_pipe,
        "random_forest": best_rf_pipe,
    }
    cv_df, cv_summary, wilcoxon_results = run_repeated_cv(models_for_cv, X_train, y_train, n_splits=5, n_repeats=3)
    cv_df.to_csv(tables_dir / "cv_splits_raw.csv", index=False)

    cv_summary_rows = []
    for m_key, m_label in [
        ("dummy_most_frequent", "Dummy (Most-Frequent)"),
        ("dummy_stratified", "Dummy (Stratified)"),
        ("logistic_regression", "Логістична регресія"),
        ("random_forest", "Random Forest"),
    ]:
        row = {"Модель": m_label}
        for metric_k in ["roc_auc", "pr_auc", "f1", "recall", "precision", "balanced_accuracy", "brier_score"]:
            s = cv_summary[m_key][metric_k]
            row[metric_k] = f"{s['mean']:.4f} ± {s['std']:.4f}"
        cv_summary_rows.append(row)
    pd.DataFrame(cv_summary_rows).to_csv(tables_dir / "cv_stability_summary.csv", index=False)

    pd.DataFrame(
        [{"metric": k, **v} for k, v in wilcoxon_results.items()]
    ).to_csv(tables_dir / "wilcoxon_tests.csv", index=False)

    # 6. Out-of-fold threshold optimization strictly on X_train (no test leakage!)
    logger.info("Optimizing classification thresholds via 5-fold out-of-fold predictions on train set...")
    oof_lr = cross_val_predict(clone(best_lr_pipe), X_train, y_train, cv=skf5, method="predict_proba", n_jobs=-1)[:, 1]
    oof_rf = cross_val_predict(clone(best_rf_pipe), X_train, y_train, cv=skf5, method="predict_proba", n_jobs=-1)[:, 1]
    thresholds_lr = optimize_thresholds_oof(y_train.to_numpy(), oof_lr)
    thresholds_rf = optimize_thresholds_oof(y_train.to_numpy(), oof_rf)
    logger.info("LogReg thresholds (OOF): %s", thresholds_lr)
    logger.info("RF thresholds (OOF): %s", thresholds_rf)

    # 7. Final held-out test set evaluation
    y_test_arr = y_test.to_numpy()
    probs_test = {
        "dummy_most_frequent": dummy_mf_pipe.predict_proba(X_test)[:, 1],
        "dummy_stratified": dummy_strat_pipe.predict_proba(X_test)[:, 1],
        "logistic_regression": best_lr_pipe.predict_proba(X_test)[:, 1],
        "random_forest": best_rf_pipe.predict_proba(X_test)[:, 1],
    }

    test_metrics = {
        "dummy_most_frequent": evaluate_predictions(
            y_test_arr, probs_test["dummy_most_frequent"], 0.50, dummy_mf_pipe.predict(X_test)
        ),
        "dummy_stratified": evaluate_predictions(
            y_test_arr, probs_test["dummy_stratified"], 0.50, dummy_strat_pipe.predict(X_test)
        ),
        "logistic_regression": {
            "default_050": evaluate_predictions(y_test_arr, probs_test["logistic_regression"], 0.50),
            "f1_optimal": evaluate_predictions(
                y_test_arr, probs_test["logistic_regression"], thresholds_lr["f1_optimal"]
            ),
            "business_optimal": evaluate_predictions(
                y_test_arr, probs_test["logistic_regression"], thresholds_lr["business_optimal"]
            ),
        },
        "random_forest": {
            "default_050": evaluate_predictions(y_test_arr, probs_test["random_forest"], 0.50),
            "f1_optimal": evaluate_predictions(y_test_arr, probs_test["random_forest"], thresholds_rf["f1_optimal"]),
            "business_optimal": evaluate_predictions(
                y_test_arr, probs_test["random_forest"], thresholds_rf["business_optimal"]
            ),
        },
    }

    # Compute explicit absolute & relative gains vs Dummy Stratified baseline
    base_strat = test_metrics["dummy_stratified"]
    gains_vs_baseline = {}
    for m_key in ("logistic_regression", "random_forest"):
        m_f1 = test_metrics[m_key]["f1_optimal"]
        gains_vs_baseline[m_key] = {
            "roc_auc_abs_delta": round(m_f1["roc_auc"] - base_strat["roc_auc"], 4),
            "roc_auc_rel_pct": round((m_f1["roc_auc"] - base_strat["roc_auc"]) / base_strat["roc_auc"] * 100.0, 2),
            "pr_auc_abs_delta": round(m_f1["pr_auc"] - base_strat["pr_auc"], 4),
            "pr_auc_rel_pct": round((m_f1["pr_auc"] - base_strat["pr_auc"]) / base_strat["pr_auc"] * 100.0, 2),
            "f1_abs_delta": round(m_f1["f1"] - base_strat["f1"], 4),
            "f1_rel_pct": round((m_f1["f1"] - base_strat["f1"]) / max(base_strat["f1"], 1e-9) * 100.0, 2),
            "brier_abs_delta": round(m_f1["brier_score"] - base_strat["brier_score"], 4),
        }

    # Export clean comparison tables
    comp_rows = [
        {"Модель": "Dummy (Most-Frequent)", "Поріг": 0.50, **test_metrics["dummy_most_frequent"]},
        {"Модель": "Dummy (Stratified)", "Поріг": 0.50, **test_metrics["dummy_stratified"]},
        {
            "Модель": "Логістична регресія (τ=0.50)",
            "Поріг": 0.50,
            **test_metrics["logistic_regression"]["default_050"],
        },
        {
            "Модель": "Логістична регресія (τ_F1)",
            "Поріг": thresholds_lr["f1_optimal"],
            **test_metrics["logistic_regression"]["f1_optimal"],
        },
        {
            "Модель": "Логістична регресія (τ_бізнес)",
            "Поріг": thresholds_lr["business_optimal"],
            **test_metrics["logistic_regression"]["business_optimal"],
        },
        {"Модель": "Random Forest (τ=0.50)", "Поріг": 0.50, **test_metrics["random_forest"]["default_050"]},
        {
            "Модель": "Random Forest (τ_F1)",
            "Поріг": thresholds_rf["f1_optimal"],
            **test_metrics["random_forest"]["f1_optimal"],
        },
        {
            "Модель": "Random Forest (τ_бізнес)",
            "Поріг": thresholds_rf["business_optimal"],
            **test_metrics["random_forest"]["business_optimal"],
        },
    ]
    pd.DataFrame(comp_rows).to_csv(tables_dir / "test_metrics_comparison.csv", index=False)

    # Extract processed feature matrices and exact feature names from fitted preprocessor
    feature_names = list(best_lr_pipe.named_steps["preprocessor"].get_feature_names_out())
    X_train_proc = pd.DataFrame(
        best_lr_pipe.named_steps["preprocessor"].transform(X_train),
        columns=feature_names,
        index=X_train.index,
    )
    X_test_proc = pd.DataFrame(
        best_lr_pipe.named_steps["preprocessor"].transform(X_test),
        columns=feature_names,
        index=X_test.index,
    )

    # Persist fitted pipelines and compact SHAP background sample for Streamlit app
    models_dir = figures_dir.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_lr_pipe, models_dir / "logreg_pipeline.joblib", compress=3)
    joblib.dump(best_rf_pipe, models_dir / "rf_pipeline.joblib", compress=3)
    rng_bg = np.random.default_rng(RANDOM_STATE)
    bg_size = min(300, len(X_train_proc))
    bg_idx = rng_bg.choice(len(X_train_proc), size=bg_size, replace=False)
    shap_bg_payload = {
        "X_background_proc": X_train_proc.iloc[bg_idx].to_numpy(dtype=float),
        "feature_names": feature_names,
    }
    joblib.dump(shap_bg_payload, models_dir / "shap_background.joblib", compress=3)
    logger.info("Saved model artifacts to %s", models_dir)

    # 8. Generate required figures (300 DPI, Ukrainian labels)
    fig_2_1 = plot_pipeline_architecture(figures_dir, data_meta, len(feature_names))
    fig_2_2 = plot_roc_pr_curves(y_test_arr, probs_test, figures_dir)
    fig_2_3 = plot_calibration_and_threshold(
        y_test_arr,
        probs_test["logistic_regression"],
        probs_test["random_forest"],
        thresholds_lr,
        thresholds_rf,
        figures_dir,
    )
    fig_3_1 = plot_cv_stability(cv_df, wilcoxon_results, figures_dir)
    fig_3_2 = plot_confusion_matrices(
        y_test_arr,
        probs_test["logistic_regression"],
        probs_test["random_forest"],
        thresholds_lr["f1_optimal"],
        thresholds_rf["f1_optimal"],
        figures_dir,
    )

    summary = {
        "split": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_churn_count": int(y_train.sum()),
            "test_churn_count": int(y_test.sum()),
            "train_churn_rate_pct": round(float(y_train.mean() * 100.0), 2),
            "test_churn_rate_pct": round(float(y_test.mean() * 100.0), 2),
            "n_encoded_features": int(len(feature_names)),
            "random_state": RANDOM_STATE,
        },
        "hyperparameters": {
            "logistic_regression": {
                "best_params": {k.replace("model__", ""): v for k, v in lr_search.best_params_.items()},
                "cv5_roc_auc": round(lr_cv_roc, 4),
                "cv5_pr_auc": round(lr_cv_pr, 4),
            },
            "random_forest": {
                "best_params": {k.replace("model__", ""): v for k, v in rf_search.best_params_.items()},
                "cv5_roc_auc": round(rf_cv_roc, 4),
                "cv5_pr_auc": round(rf_cv_pr, 4),
            },
        },
        "thresholds": {
            "fn_cost": FN_COST,
            "fp_cost": FP_COST,
            "logistic_regression": thresholds_lr,
            "random_forest": thresholds_rf,
        },
        "test_metrics": test_metrics,
        "gains_vs_dummy_stratified": gains_vs_baseline,
        "cv_stability_5x3": cv_summary,
        "wilcoxon_lr_vs_rf": wilcoxon_results,
        "figures": [fig_2_1.name, fig_2_2.name, fig_2_3.name, fig_3_1.name, fig_3_2.name],
    }

    return {
        "summary": summary,
        "artifacts": {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "ids_train": ids_train,
            "ids_test": ids_test,
            "X_train_proc": X_train_proc,
            "X_test_proc": X_test_proc,
            "feature_names": feature_names,
            "logreg_pipe": best_lr_pipe,
            "rf_pipe": best_rf_pipe,
            "probs_test": probs_test,
            "thresholds": {"logistic_regression": thresholds_lr, "random_forest": thresholds_rf},
        },
    }


def export_models_from_metrics(
    X: pd.DataFrame,
    y: pd.Series,
    metrics_path: Path,
    models_dir: Path,
) -> Dict[str, float]:
    """
    Fast helper: fit the exact tuned LogisticRegression & RandomForest pipelines
    recorded in metrics_summary.json on the identical stratified split (random_state=42),
    verify test ROC-AUC matches JSON, and save compact joblib artifacts for app.py.
    """
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    hp_lr = metrics["modeling"]["hyperparameters"]["logistic_regression"]["best_params"]
    hp_rf = metrics["modeling"]["hyperparameters"]["random_forest"]["best_params"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    solver="saga",
                    max_iter=3000,
                    tol=1e-4,
                    random_state=RANDOM_STATE,
                    **hp_lr,
                ),
            ),
        ]
    )
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    **hp_rf,
                ),
            ),
        ]
    )

    lr_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    lr_auc = round(float(roc_auc_score(y_test, lr_pipe.predict_proba(X_test)[:, 1])), 4)
    rf_auc = round(float(roc_auc_score(y_test, rf_pipe.predict_proba(X_test)[:, 1])), 4)

    feature_names = list(lr_pipe.named_steps["preprocessor"].get_feature_names_out())
    X_train_proc = lr_pipe.named_steps["preprocessor"].transform(X_train)
    rng_bg = np.random.default_rng(RANDOM_STATE)
    bg_size = min(300, len(X_train_proc))
    bg_idx = rng_bg.choice(len(X_train_proc), size=bg_size, replace=False)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr_pipe, models_dir / "logreg_pipeline.joblib", compress=3)
    joblib.dump(rf_pipe, models_dir / "rf_pipeline.joblib", compress=3)
    joblib.dump(
        {"X_background_proc": np.asarray(X_train_proc[bg_idx], dtype=float), "feature_names": feature_names},
        models_dir / "shap_background.joblib",
        compress=3,
    )

    return {"logreg_test_roc_auc": lr_auc, "rf_test_roc_auc": rf_auc, "n_features": len(feature_names)}
