"""
Single entry point for full reproducible execution of the coursework project:
1. Data download, validation, and leakage-free cleaning (IBM Telco Customer Churn)
2. Exploratory Data Analysis (EDA) + fig_1_1
3. Leakage-free ML pipeline, tuning, 5x3 CV, Wilcoxon test, calibration, thresholds + fig_2_1..3_2
4. Global & local interpretability suite (Odds Ratios, MDI vs Perm, TreeSHAP, PDP/ICE, Error Analysis) + HTML report
5. Export unified single source of truth: outputs/metrics_summary.json
6. Generate DOCX + PDF explanatory note strictly from explanatory-note-template.docx
7. Generate PPTX + PDF presentation slides
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_and_clean_data
from src.eda import run_eda
from src.interpretability import run_interpretability_suite
from src.modeling import run_modeling_pipeline

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
METRICS_JSON_PATH = OUTPUTS_DIR / "metrics_summary.json"
INTERP_HTML_PATH = OUTPUTS_DIR / "interpretability_report.html"


def run_ml_stage() -> dict:
    """Execute Phases 1.1 - 1.4 and write outputs/metrics_summary.json."""
    t0 = time.perf_counter()
    logging.info("=== STAGE 1: Data Loading & Cleaning ===")
    X, y, customer_ids, data_meta = load_and_clean_data()

    logging.info("=== STAGE 2: Exploratory Data Analysis ===")
    eda_summary = run_eda(X, y, data_meta, FIGURES_DIR, TABLES_DIR)

    logging.info("=== STAGE 3: ML Modeling, Tuning, 5x3 CV & Thresholds ===")
    modeling_bundle = run_modeling_pipeline(X, y, customer_ids, data_meta, FIGURES_DIR, TABLES_DIR)

    logging.info("=== STAGE 4: Interpretability & Error Analysis Suite ===")
    interp_summary = run_interpretability_suite(
        modeling_bundle=modeling_bundle,
        data_meta=data_meta,
        figures_dir=FIGURES_DIR,
        tables_dir=TABLES_DIR,
        report_html_path=INTERP_HTML_PATH,
    )

    all_figures = sorted([p.name for p in FIGURES_DIR.glob("*.png")])
    all_tables = sorted([p.name for p in TABLES_DIR.glob("*.csv")])

    metrics_summary = {
        "metadata": {
            "project": "Прогнозування відтоку клієнтів телекомунікаційного оператора на основі ансамблевих методів класифікації зі звітом про інтерпретованість",
            "author": "Сехін Нікіта Сергійович",
            "group": "241",
            "institution": "Військовий інститут телекомунікацій та інформатизації імені Героїв Крут",
            "year": 2026,
            "random_state": 42,
            "runtime_seconds": round(time.perf_counter() - t0, 2),
        },
        "data": data_meta,
        "eda": eda_summary,
        "modeling": modeling_bundle["summary"],
        "interpretability": interp_summary,
        "artifacts": {
            "figures": all_figures,
            "n_figures": len(all_figures),
            "tables": all_tables,
            "n_tables": len(all_tables),
            "interpretability_html": str(INTERP_HTML_PATH.relative_to(PROJECT_ROOT)),
        },
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_JSON_PATH.write_text(json.dumps(metrics_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("Saved metrics_summary.json (%d figures, %d tables) in %.1fs", len(all_figures), len(all_tables), time.perf_counter() - t0)
    return metrics_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Churn ML Coursework end-to-end pipeline.")
    parser.add_argument(
        "--stage",
        choices=["all", "ml", "report", "slides"],
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.stage in ("all", "ml"):
        run_ml_stage()

    if args.stage in ("all", "report"):
        from src.build_report import build_docx_and_pdf

        logging.info("=== STAGE 5: Building DOCX & PDF Explanatory Note ===")
        build_docx_and_pdf()

    if args.stage in ("all", "slides"):
        from src.build_slides import build_pptx_and_pdf

        logging.info("=== STAGE 6: Building PPTX & PDF Presentation ===")
        build_pptx_and_pdf()

    logging.info("=== PIPELINE COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
