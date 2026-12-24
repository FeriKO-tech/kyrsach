"""
Exploratory Data Analysis (EDA) for the IBM Telco Customer Churn dataset.
Generates summary statistics, CSV tables, and fig_1_1_class_balance_eda.png (300 DPI).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

from src.data_loader import (
    CATEGORICAL_FEATURES,
    CONTRACT_LABELS_UA,
    INTERNET_LABELS_UA,
    NUMERIC_FEATURES,
    PAYMENT_LABELS_UA,
    get_feature_label_ua,
)
from src.plot_style import PALETTE, apply_plot_style, save_figure

logger = logging.getLogger(__name__)


def run_eda(
    X: pd.DataFrame,
    y: pd.Series,
    data_meta: Dict,
    figures_dir: Path,
    tables_dir: Path,
) -> Dict:
    """Compute EDA statistics, export CSV tables, and generate fig_1_1_class_balance_eda.png."""
    apply_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = X.copy()
    df["Churn"] = y.values

    # 1. Numeric feature summary stratified by Churn
    num_summary_rows = []
    num_stats_dict = {}
    for col in NUMERIC_FEATURES:
        s_all = df[col]
        s_ret = df.loc[df["Churn"] == 0, col]
        s_ch = df.loc[df["Churn"] == 1, col]
        u_stat, p_val = mannwhitneyu(s_ret, s_ch, alternative="two-sided")

        row = {
            "feature": col,
            "feature_ua": get_feature_label_ua(col),
            "mean_all": round(float(s_all.mean()), 2),
            "std_all": round(float(s_all.std()), 2),
            "median_all": round(float(s_all.median()), 2),
            "min_all": round(float(s_all.min()), 2),
            "max_all": round(float(s_all.max()), 2),
            "mean_retained": round(float(s_ret.mean()), 2),
            "median_retained": round(float(s_ret.median()), 2),
            "mean_churn": round(float(s_ch.mean()), 2),
            "median_churn": round(float(s_ch.median()), 2),
            "mannwhitney_u": float(u_stat),
            "mannwhitney_p": float(p_val),
        }
        num_summary_rows.append(row)
        num_stats_dict[col] = row

    pd.DataFrame(num_summary_rows).to_csv(tables_dir / "eda_numeric_summary.csv", index=False)

    # 2. Categorical churn rates + chi-squared tests
    cat_summary = {}
    cat_table_rows = []
    for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "PaperlessBilling", "SeniorCitizen"]:
        ct = pd.crosstab(df[col], df["Churn"])
        chi2, p_val, _, _ = chi2_contingency(ct)
        rates = df.groupby(col)["Churn"].agg(["count", "sum", "mean"]).reset_index()
        rates["churn_rate_pct"] = (rates["mean"] * 100.0).round(2)
        cat_summary[col] = {
            "chi2": round(float(chi2), 2),
            "p_value": float(p_val),
            "categories": {
                str(r[col]): {
                    "count": int(r["count"]),
                    "churn_count": int(r["sum"]),
                    "churn_rate_pct": float(r["churn_rate_pct"]),
                }
                for _, r in rates.iterrows()
            },
        }
        for _, r in rates.iterrows():
            cat_table_rows.append(
                {
                    "feature": col,
                    "feature_ua": get_feature_label_ua(col),
                    "category": str(r[col]),
                    "count": int(r["count"]),
                    "churn_count": int(r["sum"]),
                    "churn_rate_pct": float(r["churn_rate_pct"]),
                    "chi2_p_value": float(p_val),
                }
            )

    pd.DataFrame(cat_table_rows).to_csv(tables_dir / "eda_categorical_churn_rates.csv", index=False)

    # 3. Dataset feature inventory table (for Section 1.4)
    inventory_rows = []
    for col in NUMERIC_FEATURES:
        inventory_rows.append(
            {
                "Ознака": col,
                "Опис українською": get_feature_label_ua(col),
                "Тип": "Числова (неперервна)",
                "Унікальних значень": int(df[col].nunique()),
                "Діапазон / Приклад": f"{df[col].min():.1f} – {df[col].max():.1f}",
            }
        )
    for col in CATEGORICAL_FEATURES:
        vals = sorted(df[col].unique().tolist())
        sample_str = ", ".join(vals[:3]) + (" ..." if len(vals) > 3 else "")
        inventory_rows.append(
            {
                "Ознака": col,
                "Опис українською": get_feature_label_ua(col),
                "Тип": "Бінарна" if len(vals) == 2 else f"Категоріальна ({len(vals)} рівні)",
                "Унікальних значень": int(len(vals)),
                "Діапазон / Приклад": sample_str,
            }
        )
    pd.DataFrame(inventory_rows).to_csv(tables_dir / "eda_feature_inventory.csv", index=False)

    # 4. Generate fig_1_1_class_balance_eda.png (3-panel EDA overview)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel (a): Target class distribution
    ax = axes[0]
    counts = [data_meta["n_retained"], data_meta["n_churn"]]
    pcts = [data_meta["retained_rate_pct"], data_meta["churn_rate_pct"]]
    labels = ["Залишився\n(Churn = 0)", "Відтік\n(Churn = 1)"]
    colors = [PALETTE["retained"], PALETTE["churn"]]
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="white", linewidth=1.2)
    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 110,
            f"{cnt:,}\n({pct:.1f}%)".replace(",", " "),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.22)
    ax.set_ylabel("Кількість клієнтів")
    ax.set_title("(а) Розподіл цільової змінної")

    # Panel (b): Churn rate by Contract type
    ax = axes[1]
    contract_order = ["Month-to-month", "One year", "Two year"]
    c_stats = cat_summary["Contract"]["categories"]
    c_labels = [CONTRACT_LABELS_UA[c] for c in contract_order]
    c_rates = [c_stats[c]["churn_rate_pct"] for c in contract_order]
    c_counts = [c_stats[c]["count"] for c in contract_order]
    c_colors = [PALETTE["risk"], PALETTE["accent"], PALETTE["rf"]]
    bars_c = ax.bar(c_labels, c_rates, color=c_colors, width=0.55, edgecolor="white", linewidth=1.2)
    for bar, rate, cnt in zip(bars_c, c_rates, c_counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.2,
            f"{rate:.1f}%\n(n = {cnt:,})".replace(",", " "),
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )
    ax.set_ylim(0, max(c_rates) * 1.26)
    ax.set_ylabel("Частка відтоку (%)")
    ax.set_title("(б) Рівень відтоку за типом контракту")

    # Panel (c): Tenure distribution by Churn (overlapping density histograms + medians)
    ax = axes[2]
    t_ret = df.loc[df["Churn"] == 0, "tenure"]
    t_ch = df.loc[df["Churn"] == 1, "tenure"]
    bins = np.linspace(0, 72, 25)
    ax.hist(
        t_ret,
        bins=bins,
        density=True,
        alpha=0.50,
        color=PALETTE["retained"],
        edgecolor="white",
        label=f"Залишився (мед. = {t_ret.median():.0f} міс.)",
    )
    ax.hist(
        t_ch,
        bins=bins,
        density=True,
        alpha=0.55,
        color=PALETTE["churn"],
        edgecolor="white",
        label=f"Відтік (мед. = {t_ch.median():.0f} міс.)",
    )
    ax.axvline(t_ret.median(), color=PALETTE["retained"], linestyle="--", linewidth=1.8)
    ax.axvline(t_ch.median(), color=PALETTE["churn"], linestyle="--", linewidth=1.8)
    ax.set_xlabel("Стаж клієнта, tenure (міс.)")
    ax.set_ylabel("Щільність розподілу")
    ax.set_title("(в) Розподіл стажу за класами відтоку")
    ax.legend(loc="upper right", fontsize=8.5)

    n_fmt = f"{data_meta['n_rows_clean']:,}".replace(",", " ")
    fig.suptitle(
        f"Розвідувальний аналіз набору даних IBM Telco Customer Churn (n = {n_fmt})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig_path = save_figure(fig, figures_dir / "fig_1_1_class_balance_eda.png")
    logger.info("Saved EDA figure to %s", fig_path)

    return {
        "numeric_summary": num_stats_dict,
        "categorical_churn_rates": cat_summary,
        "figure": str(fig_path.name),
    }
