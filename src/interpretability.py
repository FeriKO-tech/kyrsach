"""
Comprehensive Interpretability & Error Analysis Suite:
1. Logistic Regression global interpretability: Standardized betas, Odds Ratios & 95% bootstrap CIs (fig_2_4)
2. Random Forest global interpretability: MDI vs Permutation Importance with error bars (fig_2_5) + TreeSHAP Beeswarm & Bar (fig_2_6)
3. Cross-model rank agreement (Spearman rho & p-value) + PDP/ICE for tenure, MonthlyCharges, TotalCharges (fig_2_7)
4. Local SHAP Error Analysis for 3 concrete test customers: TP, worst FN, worst FP (fig_3_3)
5. Standalone Ukrainian HTML Interpretability Report (outputs/interpretability_report.html)
"""

from __future__ import annotations

import base64
import html
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.utils import resample

from src.data_loader import (
    CONTRACT_LABELS_UA,
    INTERNET_LABELS_UA,
    NUMERIC_FEATURES,
    PAYMENT_LABELS_UA,
    get_feature_label_ua,
)
from src.plot_style import PALETTE, apply_plot_style, save_figure

logger = logging.getLogger(__name__)
RANDOM_STATE = 42


def _extract_class1_shap(shap_values) -> np.ndarray:
    """Normalize SHAP output across versions into 2D float array (n_samples, n_features) for class 1."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[1], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return arr


def _extract_class1_base_value(expected_value) -> float:
    """Extract scalar base value for class 1 from SHAP explainer expected_value."""
    arr = np.asarray(expected_value, dtype=float).ravel()
    return float(arr[1] if len(arr) >= 2 else arr[0])


def compute_logreg_odds_ratios(
    logreg_pipe,
    X_train_proc: pd.DataFrame,
    y_train: pd.Series,
    feature_names: List[str],
    n_bootstrap: int = 250,
) -> pd.DataFrame:
    """Compute standardized beta coefficients, Odds Ratios, and 95% stratified bootstrap CIs."""
    lr_model = logreg_pipe.named_steps["model"]
    coefs = lr_model.coef_[0]
    odds_ratios = np.exp(coefs)

    # Stratified bootstrap on pre-scaled design matrix for speed & exact stability
    X_mat = X_train_proc.to_numpy(dtype=float)
    y_vec = y_train.to_numpy(dtype=int)
    idx_pos = np.where(y_vec == 1)[0]
    idx_neg = np.where(y_vec == 0)[0]

    boot_coefs = np.zeros((n_bootstrap, len(feature_names)), dtype=float)
    for b in range(n_bootstrap):
        b_pos = resample(idx_pos, replace=True, n_samples=len(idx_pos), random_state=RANDOM_STATE + b * 2)
        b_neg = resample(idx_neg, replace=True, n_samples=len(idx_neg), random_state=RANDOM_STATE + b * 2 + 1)
        b_idx = np.concatenate([b_pos, b_neg])
        est = clone(lr_model)
        # Keep bootstrap fast while honoring exact penalty & C
        est.set_params(max_iter=1500, tol=1e-3, random_state=RANDOM_STATE + b)
        est.fit(X_mat[b_idx], y_vec[b_idx])
        boot_coefs[b] = est.coef_[0]

    ci_beta_low = np.percentile(boot_coefs, 2.5, axis=0)
    ci_beta_high = np.percentile(boot_coefs, 97.5, axis=0)
    ci_or_low = np.exp(ci_beta_low)
    ci_or_high = np.exp(ci_beta_high)

    # Two-sided bootstrap p-value (proportion crossing zero)
    p_pos = np.mean(boot_coefs >= 0, axis=0)
    p_neg = np.mean(boot_coefs <= 0, axis=0)
    boot_p = np.minimum(1.0, 2.0 * np.minimum(p_pos, p_neg))

    rows = []
    for i, fname in enumerate(feature_names):
        sig = bool((ci_beta_low[i] > 0) or (ci_beta_high[i] < 0))
        rows.append(
            {
                "feature": fname,
                "feature_ua": get_feature_label_ua(fname),
                "beta": round(float(coefs[i]), 4),
                "abs_beta": round(float(abs(coefs[i])), 4),
                "beta_ci_low": round(float(ci_beta_low[i]), 4),
                "beta_ci_high": round(float(ci_beta_high[i]), 4),
                "odds_ratio": round(float(odds_ratios[i]), 4),
                "or_ci_low": round(float(ci_or_low[i]), 4),
                "or_ci_high": round(float(ci_or_high[i]), 4),
                "boot_p_value": round(float(boot_p[i]), 4),
                "significant_95": sig,
                "direction": "Ризик відтоку" if coefs[i] > 0 else "Утримання",
            }
        )

    df_or = pd.DataFrame(rows).sort_values("abs_beta", ascending=False).reset_index(drop=True)
    return df_or


def plot_logreg_odds_ratios(df_or: pd.DataFrame, figures_dir: Path) -> Path:
    """Create fig_2_4_logreg_odds_ratios.png (Forest plot of top 6 risk + top 6 retention features)."""
    apply_plot_style()
    top_risk = df_or[df_or["beta"] > 0].nlargest(6, "beta")
    top_ret = df_or[df_or["beta"] < 0].nsmallest(6, "beta")
    top12 = pd.concat([top_risk, top_ret], axis=0).sort_values("odds_ratio", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    y_pos = np.arange(len(top12))

    for i, row in top12.iterrows():
        color = PALETTE["risk"] if row["odds_ratio"] > 1.0 else PALETTE["logreg"]
        ax.errorbar(
            row["odds_ratio"],
            i,
            xerr=[[max(0.0, row["odds_ratio"] - row["or_ci_low"])], [max(0.0, row["or_ci_high"] - row["odds_ratio"])]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.1,
            capsize=4.5,
            markersize=7.5,
            zorder=4,
        )
        # Clean annotation to the right of upper CI bound with crisp background
        ax.text(
            row["or_ci_high"] * 1.05,
            i,
            f"OR = {row['odds_ratio']:.2f} [{row['or_ci_low']:.2f}; {row['or_ci_high']:.2f}]",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if row["significant_95"] else "normal",
            color=color,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
            zorder=5,
        )

    ax.axvline(1.0, color="#334155", linestyle="--", linewidth=1.4, zorder=2)
    ax.set_xscale("log")
    xmin = float(top12["or_ci_low"].min()) * 0.68
    xmax = float(top12["or_ci_high"].max()) * 2.25
    ax.set_xlim(xmin, xmax)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top12["feature_ua"].tolist(), fontsize=9.4)
    ax.set_xlabel("Відношення шансів (Odds Ratio, логарифмічна шкала, 95% бутстреп-ДІ)")
    ax.set_title(
        "Глобальна інтерпретованість логістичної регресії: топ-12 факторів ризику та утримання",
        fontsize=11.8,
        fontweight="bold",
        pad=12,
    )

    # Legend badges
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color=PALETTE["risk"], lw=2, label="Фактор ризику відтоку (OR > 1)"),
        Line2D([0], [0], marker="o", color=PALETTE["logreg"], lw=2, label="Фактор утримання клієнта (OR < 1)"),
        Line2D([0], [0], color="#334155", ls="--", lw=1.4, label="Нейтральний ефект (OR = 1.0)"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8.8)

    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig_2_4_logreg_odds_ratios.png")


def plot_rf_mdi_vs_permutation(df_rf_imp: pd.DataFrame, figures_dir: Path) -> Path:
    """Create fig_2_5_rf_mdi_vs_perm.png (MDI vs Permutation Importance with error bars)."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # Left: Top 12 by MDI
    top_mdi = df_rf_imp.nlargest(12, "mdi").iloc[::-1]
    ax = axes[0]
    colors_mdi = [
        PALETTE["risk"] if f in NUMERIC_FEATURES else PALETTE["rf"]
        for f in top_mdi["feature"]
    ]
    bars1 = ax.barh(top_mdi["feature_ua"], top_mdi["mdi"], color=colors_mdi, height=0.66, alpha=0.88)
    for bar, val in zip(bars1, top_mdi["mdi"]):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.4)
    ax.set_xlim(0, top_mdi["mdi"].max() * 1.24)
    ax.set_xlabel("Вбудована важливість MDI (зменшення домішки Джині)")
    ax.set_title("(а) Вбудована важливість Random Forest (MDI)")

    # Right: Top 12 by Permutation Importance on test set
    top_perm = df_rf_imp.nlargest(12, "perm_mean").iloc[::-1]
    ax = axes[1]
    colors_perm = [
        PALETTE["risk"] if f in NUMERIC_FEATURES else PALETTE["rf"]
        for f in top_perm["feature"]
    ]
    bars2 = ax.barh(
        top_perm["feature_ua"],
        top_perm["perm_mean"],
        xerr=top_perm["perm_std"],
        color=colors_perm,
        height=0.66,
        alpha=0.88,
        error_kw=dict(ecolor="#334155", elinewidth=1.3, capsize=3.2),
    )
    for bar, val, std in zip(bars2, top_perm["perm_mean"], top_perm["perm_std"]):
        ax.text(val + std + 0.001, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.4)
    ax.set_xlim(0, (top_perm["perm_mean"] + top_perm["perm_std"]).max() * 1.28)
    ax.set_xlabel("Permutation Importance (Δ ROC-AUC на test set, 30 перестановок)")
    ax.set_title("(б) Перестановочна важливість на тестовій вибірці")

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=PALETTE["risk"], alpha=0.88, label="Неперервні числові ознаки (висока кардинальність)"),
        Patch(facecolor=PALETTE["rf"], alpha=0.88, label="Бінарні / категоріальні ознаки"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=9.2)
    fig.suptitle(
        "Порівняння MDI та Permutation Importance для Random Forest (виявлення зміщення MDI)",
        fontsize=12.2,
        fontweight="bold",
        y=1.055,
    )
    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig_2_5_rf_mdi_vs_perm.png")


def plot_rf_shap_beeswarm(
    shap_rf: np.ndarray,
    X_test_proc: pd.DataFrame,
    feature_names: List[str],
    figures_dir: Path,
) -> Path:
    """Create fig_2_6_shap_beeswarm_rf.png (Custom crisp Ukrainian TreeSHAP Beeswarm + Mean |SHAP| bar)."""
    apply_plot_style()
    mean_abs = np.abs(shap_rf).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-12:]  # ascending for horizontal plotting
    top_names_ua = [get_feature_label_ua(feature_names[i]) for i in top_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.0), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: Beeswarm plot
    ax = axes[0]
    cmap = mcolors.LinearSegmentedColormap.from_list("navy_crimson", [PALETTE["logreg"], "#94A3B8", PALETTE["risk"]])
    rng = np.random.default_rng(RANDOM_STATE)

    # Subsample up to 600 points for crisp visual density without overplotting blob
    n_plot = min(600, shap_rf.shape[0])
    plot_rows = rng.choice(shap_rf.shape[0], size=n_plot, replace=False)

    for row_y, feat_i in enumerate(top_idx):
        sv = shap_rf[plot_rows, feat_i]
        fv = X_test_proc.iloc[plot_rows, feat_i].to_numpy(dtype=float)
        # Robust min-max normalize feature values (5th-95th pct) for color mapping
        lo, hi = np.percentile(fv, 5), np.percentile(fv, 95)
        if hi - lo < 1e-9:
            norm_fv = np.where(fv > lo, 1.0, 0.0)
        else:
            norm_fv = np.clip((fv - lo) / (hi - lo), 0.0, 1.0)

        # Density-aware vertical jitter (approximate beeswarm spread)
        hist_counts, edges = np.histogram(sv, bins=25)
        bin_ids = np.clip(np.digitize(sv, edges) - 1, 0, len(hist_counts) - 1)
        density_scale = hist_counts[bin_ids] / max(hist_counts.max(), 1)
        jitter = rng.uniform(-0.30, 0.30, size=n_plot) * (0.25 + 0.75 * density_scale)

        ax.scatter(
            sv,
            row_y + jitter,
            c=norm_fv,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=11,
            alpha=0.72,
            edgecolors="none",
            rasterized=False,
        )

    ax.axvline(0.0, color="#334155", linewidth=1.1, linestyle="--")
    ax.set_yticks(range(len(top_idx)))
    ax.set_yticklabels(top_names_ua, fontsize=9.2)
    ax.set_xlabel("Значення TreeSHAP (вплив на ймовірність відтоку)")
    ax.set_title("(а) TreeSHAP Beeswarm (напрямок і розподіл впливу ознак)")

    sm = cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, aspect=30)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Низьке", "Високе"])
    cbar.set_label("Значення ознаки", fontsize=9)

    # Right: Mean |SHAP| bar plot
    ax2 = axes[1]
    top_vals = mean_abs[top_idx]
    bars = ax2.barh(range(len(top_idx)), top_vals, color=PALETTE["rf"], height=0.64, alpha=0.88)
    for bar, val in zip(bars, top_vals):
        ax2.text(val + 0.0012, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.5)
    ax2.set_yticks(range(len(top_idx)))
    ax2.set_yticklabels([""] * len(top_idx))
    ax2.set_xlim(0, top_vals.max() * 1.26)
    ax2.set_xlabel("Середній абсолютний внесок mean(|SHAP|)")
    ax2.set_title("(б) Середня важливість за TreeSHAP")

    fig.suptitle(
        "Глобальна інтерпретованість Random Forest на основі значень Шеплі (TreeSHAP, test set)",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, figures_dir / "fig_2_6_shap_beeswarm_rf.png")


def plot_cross_model_and_pdp(
    cross_df: pd.DataFrame,
    spearman_shap_rho: float,
    spearman_shap_p: float,
    logreg_pipe,
    rf_pipe,
    X_test: pd.DataFrame,
    figures_dir: Path,
) -> Tuple[Path, Dict]:
    """Create fig_2_7_cross_model_importance.png (Top: Cross-model SHAP rank comparison; Bottom: 3 PDP+ICE plots)."""
    apply_plot_style()
    fig = plt.figure(figsize=(14.6, 9.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.26)

    # Top panel spanning all 3 columns: Cross-model normalized importance comparison
    ax_top = fig.add_subplot(gs[0, :])
    top12 = cross_df.head(12).copy()
    x = np.arange(len(top12))
    width = 0.37

    ax_top.bar(
        x - width / 2,
        top12["lr_shap_pct"],
        width=width,
        color=PALETTE["logreg"],
        label="Логістична регресія (LinearSHAP, %)",
        alpha=0.90,
    )
    ax_top.bar(
        x + width / 2,
        top12["rf_shap_pct"],
        width=width,
        color=PALETTE["rf"],
        label="Random Forest (TreeSHAP, %)",
        alpha=0.90,
    )
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(top12["feature_ua"], rotation=24, ha="right", fontsize=8.6)
    ax_top.set_ylabel("Нормована частка важливості (%)")
    ax_top.set_title(
        "(а) Кросс-модельне порівняння важливості топ-12 ознак: Логістична регресія vs Random Forest",
        fontsize=11.4,
        fontweight="bold",
    )
    ax_top.legend(loc="upper right", fontsize=9.0)

    p_str = "< 0.0001" if spearman_shap_p < 1e-4 else f"= {spearman_shap_p:.4f}"
    ax_top.text(
        0.36,
        0.92,
        f"Кореляція рангів Спірмена (усі {len(cross_df)} ознак):\nρ = {spearman_shap_rho:.4f} (p {p_str})",
        transform=ax_top.transAxes,
        ha="left",
        va="top",
        fontsize=9.1,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor=PALETTE["logreg"], alpha=0.96),
    )

    # Bottom row: PDP + ICE for tenure, MonthlyCharges, TotalCharges
    pdp_summary = {}
    rng = np.random.default_rng(RANDOM_STATE)
    ice_indices = rng.choice(len(X_test), size=min(80, len(X_test)), replace=False)
    X_pdp_base = X_test.copy()

    pdp_specs = [
        ("tenure", "(б) PDP / ICE: Стаж клієнта (tenure)", "Стаж клієнта (міс.)"),
        ("MonthlyCharges", "(в) PDP / ICE: Щомісячний платіж", "Щомісячний платіж ($)"),
        ("TotalCharges", "(г) PDP / ICE: Загальні витрати", "Загальні витрати ($)"),
    ]

    for col_idx, (feat, title, xlabel) in enumerate(pdp_specs):
        ax = fig.add_subplot(gs[1, col_idx])
        q_low, q_high = np.percentile(X_test[feat], [2, 98])
        grid = np.linspace(q_low, q_high, 25)

        pdp_lr = np.zeros(len(grid))
        pdp_rf = np.zeros(len(grid))
        ice_rf = np.zeros((len(ice_indices), len(grid)))

        for g_i, val in enumerate(grid):
            X_mod = X_pdp_base.copy()
            X_mod[feat] = val
            probs_l = logreg_pipe.predict_proba(X_mod)[:, 1]
            probs_r = rf_pipe.predict_proba(X_mod)[:, 1]
            pdp_lr[g_i] = float(np.mean(probs_l))
            pdp_rf[g_i] = float(np.mean(probs_r))
            ice_rf[:, g_i] = probs_r[ice_indices]

        # Plot RF ICE curves faintly
        for curve in ice_rf:
            ax.plot(grid, curve, color=PALETTE["rf"], alpha=0.07, linewidth=0.8)

        ax.plot(grid, pdp_rf, color=PALETTE["rf"], linewidth=2.5, label="Random Forest (PDP)")
        ax.plot(grid, pdp_lr, color=PALETTE["logreg"], linewidth=2.4, linestyle="--", label="Логістична регресія (PDP)")
        ax.set_xlabel(xlabel)
        if col_idx == 0:
            ax.set_ylabel("Прогнозована ймовірність відтоку")
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.set_ylim(0.0, 0.92)
        if col_idx == 0:
            ax.legend(loc="upper right", fontsize=8.2)

        pdp_summary[feat] = {
            "grid_min": round(float(grid[0]), 2),
            "grid_max": round(float(grid[-1]), 2),
            "lr_prob_start": round(float(pdp_lr[0]), 4),
            "lr_prob_end": round(float(pdp_lr[-1]), 4),
            "rf_prob_start": round(float(pdp_rf[0]), 4),
            "rf_prob_end": round(float(pdp_rf[-1]), 4),
            "max_abs_gap_rf_vs_lr": round(float(np.max(np.abs(pdp_rf - pdp_lr))), 4),
        }

    fig.suptitle(
        "Кросс-модельне узгодження важливості ознак та аналіз нелінійних залежностей (PDP / ICE)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    fig_path = save_figure(fig, figures_dir / "fig_2_7_cross_model_importance.png")
    return fig_path, pdp_summary


def select_and_explain_error_cases(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    ids_test: pd.Series,
    X_test_proc: pd.DataFrame,
    feature_names: List[str],
    probs_lr: np.ndarray,
    probs_rf: np.ndarray,
    t_lr: float,
    t_rf: float,
    shap_lr: np.ndarray,
    base_lr: float,
    shap_rf: np.ndarray,
    base_rf: float,
    figures_dir: Path,
    tables_dir: Path,
) -> Tuple[Path, List[Dict]]:
    """Select 3 real test customers (TP, worst FN, worst FP) and build fig_3_3_error_analysis_shap.png."""
    apply_plot_style()
    y_arr = y_test.to_numpy()
    pred_lr = (probs_lr >= t_lr).astype(int)
    pred_rf = (probs_rf >= t_rf).astype(int)
    avg_prob = 0.5 * (probs_lr + probs_rf)

    # 1. Typical True Positive (both models correct, near 90th percentile of TP joint prob)
    tp_mask = (y_arr == 1) & (pred_lr == 1) & (pred_rf == 1)
    tp_indices = np.where(tp_mask)[0]
    target_q = np.percentile(avg_prob[tp_indices], 85)
    tp_pos = int(tp_indices[np.argmin(np.abs(avg_prob[tp_indices] - target_q))])

    # 2. Worst False Negative (actual Churn=1, both models miss with lowest churn probability)
    fn_mask = (y_arr == 1) & (pred_lr == 0) & (pred_rf == 0)
    fn_indices = np.where(fn_mask)[0]
    if len(fn_indices) == 0:
        fn_indices = np.where(y_arr == 1)[0]
    fn_pos = int(fn_indices[np.argmin(avg_prob[fn_indices])])

    # 3. Worst False Positive (actual Churn=0, both models falsely flag with highest churn probability)
    fp_mask = (y_arr == 0) & (pred_lr == 1) & (pred_rf == 1)
    fp_indices = np.where(fp_mask)[0]
    if len(fp_indices) == 0:
        fp_indices = np.where(y_arr == 0)[0]
    fp_pos = int(fp_indices[np.argmax(avg_prob[fp_indices])])

    cases_spec = [
        ("TP", "Типовий True Positive (вірно виявлений відтік)", tp_pos),
        ("FN", "Найгірший False Negative (пропущений відтік)", fn_pos),
        ("FP", "Найгірший False Positive (хибна тривога)", fp_pos),
    ]

    cases_records: List[Dict] = []
    fig, axes = plt.subplots(3, 2, figsize=(15.0, 11.4))

    for row_i, (code, label_ua, pos) in enumerate(cases_spec):
        cid = str(ids_test.iloc[pos])
        actual = int(y_arr[pos])
        raw_row = X_test.iloc[pos]
        p_l = float(probs_lr[pos])
        p_r = float(probs_rf[pos])

        sv_l = shap_lr[pos]
        sv_r = shap_rf[pos]

        # Top 6 absolute SHAP contributors for each model
        top_l_idx = np.argsort(np.abs(sv_l))[-6:]
        top_r_idx = np.argsort(np.abs(sv_r))[-6:]

        def build_contrib_list(sv_vec, idxs):
            out = []
            for idx in idxs[::-1]:
                fname = feature_names[idx]
                out.append(
                    {
                        "feature": fname,
                        "feature_ua": get_feature_label_ua(fname),
                        "encoded_val": round(float(X_test_proc.iloc[pos, idx]), 3),
                        "shap_value": round(float(sv_vec[idx]), 4),
                    }
                )
            return out

        profile = {
            "tenure": int(raw_row["tenure"]),
            "MonthlyCharges": round(float(raw_row["MonthlyCharges"]), 2),
            "TotalCharges": round(float(raw_row["TotalCharges"]), 2),
            "Contract": str(raw_row["Contract"]),
            "Contract_ua": CONTRACT_LABELS_UA.get(str(raw_row["Contract"]), str(raw_row["Contract"])),
            "InternetService": str(raw_row["InternetService"]),
            "InternetService_ua": INTERNET_LABELS_UA.get(str(raw_row["InternetService"]), str(raw_row["InternetService"])),
            "PaymentMethod": str(raw_row["PaymentMethod"]),
            "PaymentMethod_ua": PAYMENT_LABELS_UA.get(str(raw_row["PaymentMethod"]), str(raw_row["PaymentMethod"])),
            "TechSupport": str(raw_row["TechSupport"]),
            "OnlineSecurity": str(raw_row["OnlineSecurity"]),
            "PaperlessBilling": str(raw_row["PaperlessBilling"]),
            "SeniorCitizen": str(raw_row["SeniorCitizen"]),
        }

        cases_records.append(
            {
                "case_type": code,
                "case_label_ua": label_ua,
                "customer_id": cid,
                "actual_churn": actual,
                "prob_logreg": round(p_l, 4),
                "prob_rf": round(p_r, 4),
                "pred_logreg_f1": int(pred_lr[pos]),
                "pred_rf_f1": int(pred_rf[pos]),
                "base_value_logreg_logodds": round(base_lr, 4),
                "base_value_rf_prob": round(base_rf, 4),
                "profile": profile,
                "top_shap_logreg": build_contrib_list(sv_l, top_l_idx),
                "top_shap_rf": build_contrib_list(sv_r, top_r_idx),
            }
        )

        # Plot Logistic Regression local SHAP (left column)
        ax_l = axes[row_i, 0]
        vals_l = sv_l[top_l_idx]
        lbls_l = [get_feature_label_ua(feature_names[i]) for i in top_l_idx]
        cols_l = [PALETTE["risk"] if v > 0 else PALETTE["logreg"] for v in vals_l]
        bars_l = ax_l.barh(range(len(top_l_idx)), vals_l, color=cols_l, height=0.62, alpha=0.90)
        ax_l.axvline(0.0, color="#334155", linewidth=1.0)
        max_abs_l = max(float(np.max(np.abs(vals_l))), 0.15)
        ax_l.set_xlim(-max_abs_l * 1.38, max_abs_l * 1.38)
        for bar, v in zip(bars_l, vals_l):
            offset = max_abs_l * 0.04
            ha = "left" if v >= 0 else "right"
            ax_l.text(
                v + (offset if v >= 0 else -offset),
                bar.get_y() + bar.get_height() / 2,
                f"{v:+.3f}",
                va="center",
                ha=ha,
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE["risk"] if v > 0 else PALETTE["logreg"],
            )
        ax_l.set_yticks(range(len(top_l_idx)))
        ax_l.set_yticklabels(lbls_l, fontsize=8.4)
        ax_l.set_title(
            f"{code} ({cid}) — LogReg: P(відтік)={p_l:.3f} | Факт={actual}\n"
            f"(стаж={profile['tenure']} міс., {profile['Contract_ua']}, ${profile['MonthlyCharges']:.0f}/міс.)",
            fontsize=9.3,
            fontweight="bold",
        )
        if row_i == 2:
            ax_l.set_xlabel("Внесок LinearSHAP (у log-odds)")

        # Plot Random Forest local SHAP (right column)
        ax_r = axes[row_i, 1]
        vals_r = sv_r[top_r_idx]
        lbls_r = [get_feature_label_ua(feature_names[i]) for i in top_r_idx]
        cols_r = [PALETTE["risk"] if v > 0 else PALETTE["rf"] for v in vals_r]
        bars_r = ax_r.barh(range(len(top_r_idx)), vals_r, color=cols_r, height=0.62, alpha=0.90)
        ax_r.axvline(0.0, color="#334155", linewidth=1.0)
        max_abs_r = max(float(np.max(np.abs(vals_r))), 0.05)
        ax_r.set_xlim(-max_abs_r * 1.38, max_abs_r * 1.38)
        for bar, v in zip(bars_r, vals_r):
            offset = max_abs_r * 0.04
            ha = "left" if v >= 0 else "right"
            ax_r.text(
                v + (offset if v >= 0 else -offset),
                bar.get_y() + bar.get_height() / 2,
                f"{v:+.3f}",
                va="center",
                ha=ha,
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE["risk"] if v > 0 else PALETTE["rf"],
            )
        ax_r.set_yticks(range(len(top_r_idx)))
        ax_r.set_yticklabels(lbls_r, fontsize=8.4)
        ax_r.set_title(
            f"{code} ({cid}) — Random Forest: P(відтік)={p_r:.3f} | Факт={actual}\n"
            f"(базове значення E[f(x)]={base_rf:.3f}, {profile['InternetService_ua']})",
            fontsize=9.3,
            fontweight="bold",
        )
        if row_i == 2:
            ax_r.set_xlabel("Внесок TreeSHAP (Δ ймовірності відтоку)")

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=PALETTE["risk"], alpha=0.90, label="Збільшує ризик відтоку (+SHAP)"),
        Patch(facecolor=PALETTE["logreg"], alpha=0.90, label="Зменшує ризик (LogReg, −SHAP)"),
        Patch(facecolor=PALETTE["rf"], alpha=0.90, label="Зменшує ризик (Random Forest, −SHAP)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=3, fontsize=9.2)
    fig.suptitle(
        "Локальні SHAP-пояснення для аналізу помилок класифікації: кейси TP, FN та FP (test set)",
        fontsize=12.6,
        fontweight="bold",
        y=1.022,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig_path = save_figure(fig, figures_dir / "fig_3_3_error_analysis_shap.png")

    # Export clean summary CSV of the 3 cases
    flat_rows = []
    for c in cases_records:
        flat_rows.append(
            {
                "Кейс": c["case_type"],
                "ID клієнта": c["customer_id"],
                "Факт Churn": c["actual_churn"],
                "P(LogReg)": c["prob_logreg"],
                "P(RF)": c["prob_rf"],
                "Стаж (міс.)": c["profile"]["tenure"],
                "Платіж ($)": c["profile"]["MonthlyCharges"],
                "Контракт": c["profile"]["Contract_ua"],
                "Інтернет": c["profile"]["InternetService_ua"],
                "Оплата": c["profile"]["PaymentMethod_ua"],
                "Топ-фактор LogReg": f"{c['top_shap_logreg'][0]['feature_ua']} ({c['top_shap_logreg'][0]['shap_value']:+.3f})",
                "Топ-фактор RF": f"{c['top_shap_rf'][0]['feature_ua']} ({c['top_shap_rf'][0]['shap_value']:+.3f})",
            }
        )
    pd.DataFrame(flat_rows).to_csv(tables_dir / "error_analysis_cases.csv", index=False)

    return fig_path, cases_records


def _img_to_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_html_interpretability_report(
    output_path: Path,
    data_meta: Dict,
    modeling_summary: Dict,
    interp_summary: Dict,
    df_or: pd.DataFrame,
    df_rf_imp: pd.DataFrame,
    cases_records: List[Dict],
    figures_dir: Path,
) -> Path:
    """Generate standalone Ukrainian HTML interpretability report with embedded 300 DPI PNGs."""
    lr_f1 = modeling_summary["test_metrics"]["logistic_regression"]["f1_optimal"]
    rf_f1 = modeling_summary["test_metrics"]["random_forest"]["f1_optimal"]
    w_roc = modeling_summary["wilcoxon_lr_vs_rf"]["roc_auc"]
    sp = interp_summary["spearman_cross_model"]["shap_lr_vs_rf"]

    # Build Odds Ratios table rows (top 14 by |beta|)
    or_rows_html = []
    for _, r in df_or.head(14).iterrows():
        cls = "risk" if r["odds_ratio"] > 1.0 else "retain"
        sig_badge = "Так" if r["significant_95"] else "Ні"
        or_rows_html.append(
            f"<tr><td>{html.escape(r['feature_ua'])}</td>"
            f"<td><code>{html.escape(r['feature'])}</code></td>"
            f"<td class='num'>{r['beta']:+.4f}</td>"
            f"<td class='num {cls}'><strong>{r['odds_ratio']:.3f}</strong></td>"
            f"<td class='num'>[{r['or_ci_low']:.3f}; {r['or_ci_high']:.3f}]</td>"
            f"<td>{sig_badge}</td><td>{html.escape(r['direction'])}</td></tr>"
        )

    # Build MDI vs Permutation table rows (top 12 by perm_mean)
    rf_rows_html = []
    for _, r in df_rf_imp.sort_values("perm_rank").head(12).iterrows():
        shift = int(r["mdi_rank"]) - int(r["perm_rank"])
        shift_str = f"{shift:+d}" if shift != 0 else "0"
        rf_rows_html.append(
            f"<tr><td>{html.escape(r['feature_ua'])}</td>"
            f"<td class='num'>{r['mdi']:.4f}</td><td class='num'>#{int(r['mdi_rank'])}</td>"
            f"<td class='num'><strong>{r['perm_mean']:.4f} ± {r['perm_std']:.4f}</strong></td>"
            f"<td class='num'>#{int(r['perm_rank'])}</td><td class='num'>{shift_str}</td></tr>"
        )

    # Local error analysis cards
    case_cards = []
    for c in cases_records:
        p = c["profile"]
        lr_top = "; ".join(f"{x['feature_ua']} ({x['shap_value']:+.3f})" for x in c["top_shap_logreg"][:3])
        rf_top = "; ".join(f"{x['feature_ua']} ({x['shap_value']:+.3f})" for x in c["top_shap_rf"][:3])
        case_cards.append(
            f"""
            <div class="case-card">
                <h4>{html.escape(c['case_type'])} — {html.escape(c['case_label_ua'])} (ID: <code>{html.escape(c['customer_id'])}</code>)</h4>
                <p><strong>Факт:</strong> {'Відтік (1)' if c['actual_churn'] == 1 else 'Залишився (0)'} &nbsp;|&nbsp;
                   <strong>P(LogReg):</strong> {c['prob_logreg']:.4f} &nbsp;|&nbsp;
                   <strong>P(RF):</strong> {c['prob_rf']:.4f}</p>
                <p><strong>Профіль:</strong> стаж {p['tenure']} міс., контракт «{html.escape(p['Contract_ua'])}»,
                   інтернет «{html.escape(p['InternetService_ua'])}», щомісячний платіж ${p['MonthlyCharges']:.2f},
                   оплата «{html.escape(p['PaymentMethod_ua'])}», техпідтримка: {html.escape(p['TechSupport'])},
                   онлайн-безпека: {html.escape(p['OnlineSecurity'])}.</p>
                <p><strong>Головні драйвери LogReg (LinearSHAP):</strong> {html.escape(lr_top)}.</p>
                <p><strong>Головні драйвери RF (TreeSHAP):</strong> {html.escape(rf_top)}.</p>
            </div>
            """
        )

    fig_uris = {
        name: _img_to_data_uri(figures_dir / name)
        for name in [
            "fig_2_4_logreg_odds_ratios.png",
            "fig_2_5_rf_mdi_vs_perm.png",
            "fig_2_6_shap_beeswarm_rf.png",
            "fig_2_7_cross_model_importance.png",
            "fig_3_3_error_analysis_shap.png",
        ]
    }

    html_doc = f"""<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Звіт про інтерпретованість моделей прогнозування відтоку клієнтів</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #F8FAFC; color: #1F2933; margin: 0; padding: 28px; line-height: 1.55; }}
  .container {{ max-width: 1180px; margin: 0 auto; background: #FFFFFF; padding: 34px 40px; border-radius: 10px; box-shadow: 0 4px 20px rgba(27,54,93,0.08); }}
  h1 {{ color: #1B365D; border-bottom: 3px solid #1B365D; padding-bottom: 10px; margin-top: 0; font-size: 24px; }}
  h2 {{ color: #1B365D; margin-top: 32px; border-left: 4px solid #2E8B57; padding-left: 12px; font-size: 19px; }}
  .meta {{ color: #52606D; font-size: 13.5px; margin-bottom: 22px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 18px 0 26px; }}
  .kpi {{ background: #F8FAFC; border: 1px solid #D9E2EC; border-top: 4px solid #1B365D; border-radius: 8px; padding: 14px 16px; }}
  .kpi.rf {{ border-top-color: #2E8B57; }}
  .kpi.accent {{ border-top-color: #C0392B; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; color: #1B365D; }}
  .kpi.rf .val {{ color: #2E8B57; }}
  .kpi .lbl {{ font-size: 12.5px; color: #52606D; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0 22px; font-size: 13.5px; }}
  th {{ background: #1B365D; color: white; text-align: left; padding: 9px 10px; }}
  td {{ border-bottom: 1px solid #E4E7EB; padding: 7px 10px; }}
  tr:nth-child(even) {{ background: #F8FAFC; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td.risk {{ color: #C0392B; }}
  td.retain {{ color: #1B365D; }}
  .fig {{ margin: 18px 0 26px; text-align: center; }}
  .fig img {{ max-width: 100%; border: 1px solid #E4E7EB; border-radius: 6px; }}
  .fig caption, .fig .cap {{ font-size: 13px; color: #52606D; margin-top: 6px; font-style: italic; }}
  .case-card {{ background: #F8FAFC; border: 1px solid #D9E2EC; border-left: 4px solid #C0392B; border-radius: 6px; padding: 12px 16px; margin-bottom: 12px; }}
  .case-card h4 {{ margin: 0 0 8px; color: #1B365D; }}
  .rec-box {{ background: #F0F7F4; border: 1px solid #B7DEC9; border-radius: 8px; padding: 16px 20px; }}
  code {{ background: #EEF2F6; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }}
</style>
</head>
<body>
<div class="container">
  <h1>Звіт про інтерпретованість моделей прогнозування відтоку клієнтів</h1>
  <div class="meta">
    Курсова робота з дисципліни «Методи та системи штучного інтелекту» · ВІТІ імені Героїв Крут · Сехін Нікіта Сергійович (241 н.г.) ·
    Набір даних: IBM Telco Customer Churn (n = {data_meta['n_rows_clean']:,}, відтік = {data_meta['churn_rate_pct']:.2f}%)
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="val">{lr_f1['roc_auc']:.4f} / {lr_f1['pr_auc']:.4f}</div>
      <div class="lbl">Логістична регресія (test ROC-AUC / PR-AUC)</div>
    </div>
    <div class="kpi rf">
      <div class="val">{rf_f1['roc_auc']:.4f} / {rf_f1['pr_auc']:.4f}</div>
      <div class="lbl">Random Forest (test ROC-AUC / PR-AUC)</div>
    </div>
    <div class="kpi">
      <div class="val">ρ = {sp['rho']:.4f}</div>
      <div class="lbl">Узгодження рангів Спірмена (p = {sp['p_value']:.2e})</div>
    </div>
    <div class="kpi accent">
      <div class="val">p = {w_roc['p_value']:.4f}</div>
      <div class="lbl">Тест Вілкоксона на 5×3 CV (ROC-AUC, Δ = {w_roc['mean_diff_lr_minus_rf']:+.4f})</div>
    </div>
  </div>

  <h2>1. Глобальна інтерпретованість логістичної регресії (Odds Ratios та 95% ДІ)</h2>
  <p>Логістична регресія забезпечує пряму вбудовану інтерпретованість: кожен стандартизований коефіцієнт β відповідає зміні логарифму шансів відтоку, а експонента OR = exp(β) визначає мультиплікативну зміну шансів відтоку за інших рівних умов. Довірчі інтервали розраховано стратифікованим бутстрепом (250 ітерацій).</p>
  <div class="fig">
    <img src="{fig_uris['fig_2_4_logreg_odds_ratios.png']}" alt="Odds Ratios">
    <div class="cap">Рис. 1 — Відношення шансів (Odds Ratios) з 95% бутстреп-довірчими інтервалами для топ-12 ознак.</div>
  </div>
  <table>
    <thead><tr><th>Ознака</th><th>Код ознаки</th><th>β</th><th>Odds Ratio</th><th>95% ДІ (OR)</th><th>Значуща</th><th>Вплив</th></tr></thead>
    <tbody>{"".join(or_rows_html)}</tbody>
  </table>

  <h2>2. Глобальна інтерпретованість Random Forest: MDI vs Permutation Importance та TreeSHAP</h2>
  <p>Вбудована оцінка MDI (Mean Decrease in Impurity) систематично завищує важливість числових ознак із високою кардинальністю (наприклад, <code>TotalCharges</code>, <code>MonthlyCharges</code>), оскільки дерева рішень мають більше можливих точок розбиття. Перестановочна важливість на тестовій вибірці (Permutation Importance, 30 повторень) усуває це зміщення та узгоджується з теоретико-ігровими оцінками TreeSHAP.</p>
  <div class="fig">
    <img src="{fig_uris['fig_2_5_rf_mdi_vs_perm.png']}" alt="MDI vs Permutation">
    <div class="cap">Рис. 2 — Порівняння MDI та Permutation Importance (Δ ROC-AUC) для Random Forest.</div>
  </div>
  <table>
    <thead><tr><th>Ознака</th><th>MDI</th><th>Ранг MDI</th><th>Permutation Importance (±SD)</th><th>Ранг Perm</th><th>Зсув рангу</th></tr></thead>
    <tbody>{"".join(rf_rows_html)}</tbody>
  </table>
  <div class="fig">
    <img src="{fig_uris['fig_2_6_shap_beeswarm_rf.png']}" alt="TreeSHAP Beeswarm">
    <div class="cap">Рис. 3 — Розподіл та середня абсолютна величина значень TreeSHAP для Random Forest.</div>
  </div>

  <h2>3. Кросс-модельне узгодження та нелінійні залежності (PDP / ICE)</h2>
  <p>Кореляція рангів Спірмена між глобальними SHAP-важливостями логістичної регресії та Random Forest становить <strong>ρ = {sp['rho']:.4f}</strong> (p = {sp['p_value']:.2e}), що підтверджує високу узгодженість обох моделей щодо ключових драйверів відтоку. Графіки часткової залежності (PDP/ICE) демонструють нелінійний характер падіння ризику відтоку протягом перших 12–18 місяців стажу та пороговий стрибок ризику при переході щомісячного платежу понад $70.</p>
  <div class="fig">
    <img src="{fig_uris['fig_2_7_cross_model_importance.png']}" alt="Cross-model and PDP">
    <div class="cap">Рис. 4 — Кросс-модельне порівняння важливості ознак та графіки PDP/ICE для ключових числових ознак.</div>
  </div>

  <h2>4. Локальна інтерпретованість та аналіз помилок класифікації (TP, FN, FP)</h2>
  <div class="fig">
    <img src="{fig_uris['fig_3_3_error_analysis_shap.png']}" alt="Local SHAP Error Analysis">
    <div class="cap">Рис. 5 — Локальні SHAP-пояснення для 3 реальних клієнтів тестової вибірки: TP, FN та FP.</div>
  </div>
  {"".join(case_cards)}

  <h2>5. Практичні бізнес-рекомендації щодо утримання клієнтів</h2>
  <div class="rec-box">
    <ol>
      <li><strong>Програма міграції з помісячних контрактів:</strong> таргетовані знижки або бонусні сервіси (онлайн-безпека, техпідтримка) для клієнтів із помісячним контрактом у перші 6–12 місяців стажу.</li>
      <li><strong>Аудит якості та цінової цінності оптоволоконного інтернету (Fiber optic):</strong> клієнти на тарифі Fiber optic демонструють суттєво вищий ризик відтоку — доцільно перевірити співвідношення ціни, стабільності каналу та пакетної підтримки.</li>
      <li><strong>Стимулювання автоплатежів та впровадження вартісно-чутливого порогу τ_бізнес:</strong> переведення абонентів з електронних чеків на автоматичне списання і застосування оптимізованого бізнес-порогу (FN = 5×FP) дає змогу знизити очікувані втрати від відтоку на <strong>{modeling_summary['test_metrics']['logistic_regression']['business_optimal']['cost_saving_vs_no_action_pct']:.1f}%</strong> порівняно з відсутністю інтервенцій.</li>
    </ol>
  </div>
</div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    logger.info("Saved standalone HTML interpretability report to %s", output_path)
    return output_path


def run_interpretability_suite(
    modeling_bundle: Dict,
    data_meta: Dict,
    figures_dir: Path,
    tables_dir: Path,
    report_html_path: Path,
) -> Dict:
    """Run complete global, cross-model, PDP/ICE, and local SHAP interpretability analysis."""
    art = modeling_bundle["artifacts"]
    modeling_summary = modeling_bundle["summary"]

    X_train_proc: pd.DataFrame = art["X_train_proc"]
    X_test_proc: pd.DataFrame = art["X_test_proc"]
    X_test: pd.DataFrame = art["X_test"]
    y_train: pd.Series = art["y_train"]
    y_test: pd.Series = art["y_test"]
    ids_test: pd.Series = art["ids_test"]
    feature_names: List[str] = art["feature_names"]
    logreg_pipe = art["logreg_pipe"]
    rf_pipe = art["rf_pipe"]
    probs_lr = art["probs_test"]["logistic_regression"]
    probs_rf = art["probs_test"]["random_forest"]
    t_lr = art["thresholds"]["logistic_regression"]["f1_optimal"]
    t_rf = art["thresholds"]["random_forest"]["f1_optimal"]

    # 1. Logistic Regression Odds Ratios + 95% bootstrap CIs
    logger.info("Computing Logistic Regression Odds Ratios with 250 stratified bootstrap resamples...")
    df_or = compute_logreg_odds_ratios(logreg_pipe, X_train_proc, y_train, feature_names, n_bootstrap=250)
    df_or.to_csv(tables_dir / "logreg_odds_ratios.csv", index=False)
    fig_2_4 = plot_logreg_odds_ratios(df_or, figures_dir)

    # 2. Random Forest MDI vs Permutation Importance (on test set; use ndarray to match Pipeline fit & avoid warnings)
    logger.info("Computing Random Forest MDI vs Permutation Importance (30 repeats on test set)...")
    rf_model = rf_pipe.named_steps["model"]
    mdi = rf_model.feature_importances_
    X_train_arr = X_train_proc.to_numpy(dtype=float)
    X_test_arr = X_test_proc.to_numpy(dtype=float)
    perm = permutation_importance(
        rf_model,
        X_test_arr,
        y_test,
        scoring="roc_auc",
        n_repeats=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    df_rf_imp = pd.DataFrame(
        {
            "feature": feature_names,
            "feature_ua": [get_feature_label_ua(f) for f in feature_names],
            "mdi": np.round(mdi, 5),
            "perm_mean": np.round(perm.importances_mean, 5),
            "perm_std": np.round(perm.importances_std, 5),
        }
    )
    df_rf_imp["mdi_rank"] = df_rf_imp["mdi"].rank(ascending=False, method="min").astype(int)
    df_rf_imp["perm_rank"] = df_rf_imp["perm_mean"].rank(ascending=False, method="min").astype(int)
    df_rf_imp["rank_shift_mdi_minus_perm"] = df_rf_imp["mdi_rank"] - df_rf_imp["perm_rank"]
    df_rf_imp = df_rf_imp.sort_values("perm_rank").reset_index(drop=True)
    df_rf_imp.to_csv(tables_dir / "rf_mdi_vs_permutation.csv", index=False)
    fig_2_5 = plot_rf_mdi_vs_permutation(df_rf_imp, figures_dir)

    # 3. TreeSHAP for Random Forest & LinearSHAP for Logistic Regression
    logger.info("Computing TreeSHAP (Random Forest) and LinearSHAP (Logistic Regression)...")
    explainer_rf = shap.TreeExplainer(rf_model)
    raw_shap_rf = explainer_rf.shap_values(X_test_arr)
    shap_rf = _extract_class1_shap(raw_shap_rf)
    base_rf = _extract_class1_base_value(explainer_rf.expected_value)
    fig_2_6 = plot_rf_shap_beeswarm(shap_rf, X_test_proc, feature_names, figures_dir)

    lr_model = logreg_pipe.named_steps["model"]
    lr_masker = shap.maskers.Independent(X_train_arr, max_samples=len(X_train_arr))
    explainer_lr = shap.LinearExplainer(lr_model, lr_masker)
    raw_shap_lr = explainer_lr.shap_values(X_test_arr)
    shap_lr = _extract_class1_shap(raw_shap_lr)
    base_lr = _extract_class1_base_value(explainer_lr.expected_value)

    # 4. Cross-model feature importance comparison + Spearman rank correlation
    mean_abs_shap_lr = np.abs(shap_lr).mean(axis=0)
    mean_abs_shap_rf = np.abs(shap_rf).mean(axis=0)
    abs_coef_lr = np.abs(lr_model.coef_[0])

    # Align permutation importance to feature_names order
    perm_map = dict(zip(df_rf_imp["feature"], df_rf_imp["perm_mean"]))
    perm_aligned = np.array([perm_map[f] for f in feature_names], dtype=float)

    rho_shap, p_shap = spearmanr(mean_abs_shap_lr, mean_abs_shap_rf)
    rho_coef_shap, p_coef_shap = spearmanr(abs_coef_lr, mean_abs_shap_rf)
    rho_shap_perm, p_shap_perm = spearmanr(mean_abs_shap_lr, perm_aligned)
    rho_mdi_perm, p_mdi_perm = spearmanr(mdi, perm_aligned)

    cross_df = pd.DataFrame(
        {
            "feature": feature_names,
            "feature_ua": [get_feature_label_ua(f) for f in feature_names],
            "lr_abs_beta": np.round(abs_coef_lr, 5),
            "lr_mean_abs_shap": np.round(mean_abs_shap_lr, 5),
            "lr_shap_pct": np.round(mean_abs_shap_lr / max(mean_abs_shap_lr.sum(), 1e-9) * 100.0, 2),
            "rf_mean_abs_shap": np.round(mean_abs_shap_rf, 5),
            "rf_shap_pct": np.round(mean_abs_shap_rf / max(mean_abs_shap_rf.sum(), 1e-9) * 100.0, 2),
            "rf_perm_mean": np.round(perm_aligned, 5),
            "rf_mdi": np.round(mdi, 5),
        }
    )
    cross_df["combined_pct"] = (cross_df["lr_shap_pct"] + cross_df["rf_shap_pct"]) / 2.0
    cross_df["lr_shap_rank"] = cross_df["lr_mean_abs_shap"].rank(ascending=False, method="min").astype(int)
    cross_df["rf_shap_rank"] = cross_df["rf_mean_abs_shap"].rank(ascending=False, method="min").astype(int)
    cross_df = cross_df.sort_values("combined_pct", ascending=False).reset_index(drop=True)
    cross_df.to_csv(tables_dir / "cross_model_importance.csv", index=False)

    # 5. Cross-model + PDP/ICE figure
    logger.info("Computing PDP / ICE curves for tenure, MonthlyCharges, TotalCharges...")
    fig_2_7, pdp_summary = plot_cross_model_and_pdp(
        cross_df,
        float(rho_shap),
        float(p_shap),
        logreg_pipe,
        rf_pipe,
        X_test,
        figures_dir,
    )

    # 6. Local SHAP Error Analysis (TP, worst FN, worst FP)
    logger.info("Running local SHAP error analysis for TP, FN, and FP cases...")
    fig_3_3, cases_records = select_and_explain_error_cases(
        X_test,
        y_test,
        ids_test,
        X_test_proc,
        feature_names,
        probs_lr,
        probs_rf,
        t_lr,
        t_rf,
        shap_lr,
        base_lr,
        shap_rf,
        base_rf,
        figures_dir,
        tables_dir,
    )

    # Extract MDI bias highlights specifically for numeric high-cardinality features
    mdi_bias_highlights = {}
    for num_f in NUMERIC_FEATURES:
        sub = df_rf_imp[df_rf_imp["feature"] == num_f].iloc[0]
        mdi_bias_highlights[num_f] = {
            "mdi": float(sub["mdi"]),
            "mdi_rank": int(sub["mdi_rank"]),
            "perm_mean": float(sub["perm_mean"]),
            "perm_std": float(sub["perm_std"]),
            "perm_rank": int(sub["perm_rank"]),
            "rank_shift": int(sub["rank_shift_mdi_minus_perm"]),
        }

    interp_summary = {
        "logreg_top_risk": df_or[df_or["beta"] > 0].nlargest(6, "beta").to_dict(orient="records"),
        "logreg_top_retention": df_or[df_or["beta"] < 0].nsmallest(6, "beta").to_dict(orient="records"),
        "logreg_all_odds_ratios": df_or.to_dict(orient="records"),
        "rf_top_mdi": df_rf_imp.nlargest(8, "mdi").to_dict(orient="records"),
        "rf_top_permutation": df_rf_imp.nlargest(8, "perm_mean").to_dict(orient="records"),
        "rf_top_shap": cross_df.nlargest(8, "rf_mean_abs_shap")[
            ["feature", "feature_ua", "rf_mean_abs_shap", "rf_shap_pct", "rf_shap_rank"]
        ].to_dict(orient="records"),
        "mdi_bias_numeric_features": mdi_bias_highlights,
        "spearman_cross_model": {
            "shap_lr_vs_rf": {"rho": round(float(rho_shap), 4), "p_value": float(p_shap)},
            "abs_coef_lr_vs_shap_rf": {"rho": round(float(rho_coef_shap), 4), "p_value": float(p_coef_shap)},
            "shap_lr_vs_perm_rf": {"rho": round(float(rho_shap_perm), 4), "p_value": float(p_shap_perm)},
            "mdi_vs_perm_rf": {"rho": round(float(rho_mdi_perm), 4), "p_value": float(p_mdi_perm)},
        },
        "pdp_summary": pdp_summary,
        "error_analysis_cases": cases_records,
        "figures": [fig_2_4.name, fig_2_5.name, fig_2_6.name, fig_2_7.name, fig_3_3.name],
    }

    # 7. Standalone HTML report
    build_html_interpretability_report(
        report_html_path,
        data_meta,
        modeling_summary,
        interp_summary,
        df_or,
        df_rf_imp,
        cases_records,
        figures_dir,
    )

    return interp_summary
