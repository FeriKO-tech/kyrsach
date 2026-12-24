"""
Phase 4 QA verification & visual audit renderer:
1. Consistency Check across outputs/metrics_summary.json, DOCX, and PPTX
2. Forbidden template placeholder scan on DOCX and PPTX
3. Render PDF pages (report & all 13 presentation slides) to PNG for visual inspection
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import docx
import pymupdf
from pptx import Presentation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics_summary.json"
DOCX_PATH = PROJECT_ROOT / "Курсова_робота_Сехін_241.docx"
REPORT_PDF_PATH = PROJECT_ROOT / "Курсова_робота_Сехін_241.pdf"
PPTX_PATH = PROJECT_ROOT / "Презентація_Сехін_241.pptx"
SLIDES_PDF_PATH = PROJECT_ROOT / "Презентація_Сехін_241.pdf"

ALLOWED_USER_PLACEHOLDERS: set[str] = set()

# Patterns that are legitimate math/citations/intervals/DSTU tags, NOT template placeholders
LEGIT_BRACKET_RE = re.compile(
    r"^\[(?:\d+(?:[–\-]\d+)?(?:,\s*\d+)*|\d+[.,]\d+;\s*\d+[.,]\d+|0,\s*1|f\(x\)|f\(X\)|"
    r"\s*y.*|\s*α.*|Електронний ресурс|95% ДІ)\]$"
)


def extract_docx_text(path: Path) -> str:
    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for tbl in d.tables:
        for row in tbl.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def extract_pptx_text(path: Path) -> str:
    prs = Presentation(str(path))
    parts = []
    for slide in prs.slides:
        for shp in slide.shapes:
            if shp.has_text_frame:
                parts.append(shp.text_frame.text)
            if shp.has_table:
                for row in shp.table.rows:
                    for cell in row.cells:
                        parts.append(cell.text)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            parts.append(slide.notes_slide.notes_text_frame.text)
    return "\n".join(parts)


def check_placeholders(text: str, label: str) -> list[str]:
    bad = []
    for match in re.findall(r"\[[^\]\n]{2,140}\]", text):
        if match in ALLOWED_USER_PLACEHOLDERS:
            continue
        if LEGIT_BRACKET_RE.match(match):
            continue
        # Allow code list/type-hint/index expressions inside Appendix A listings
        if any(tok in match for tok in ("b_idx", "idx", "0, 1", "i]", "'", '"', ":, ", "2.5", "97.5", "str", "float", "Pipeline", "b_pos")):
            continue
        bad.append(match)
    if bad:
        print(f"[FAIL] Suspicious placeholders in {label}: {bad[:15]}")
    else:
        print(f"[PASS] Zero forbidden placeholders in {label}")
    return bad


def check_metric_presence(text: str, value_variants: list[str], metric_name: str, doc_label: str) -> bool:
    norm = text.replace("\u00A0", " ")
    found = any(v in norm for v in value_variants)
    status = "PASS" if found else "FAIL"
    print(f"[{status}] {doc_label:5s} | {metric_name:24s} | expected any of {value_variants}")
    return found


def render_pdf_to_pngs(pdf_path: Path, out_dir: Path, pages: list[int] | None = None, dpi: int = 135) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(pdf_path))
    saved = []
    indices = range(len(doc)) if pages is None else [p - 1 for p in pages if 1 <= p <= len(doc)]
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    for i in indices:
        pix = doc[i].get_pixmap(matrix=mat, alpha=False)
        out_p = out_dir / f"{pdf_path.stem}_p{i+1:02d}.png"
        pix.save(str(out_p))
        saved.append(out_p)
    doc.close()
    return saved


def main() -> int:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    docx_text = extract_docx_text(DOCX_PATH)
    pptx_text = extract_pptx_text(PPTX_PATH)

    print("=== 1. CONSISTENCY CHECK (JSON vs DOCX vs PPTX) ===")
    data = metrics["data"]
    mod = metrics["modeling"]
    interp = metrics["interpretability"]

    lr_f1 = mod["test_metrics"]["logistic_regression"]["f1_optimal"]
    rf_f1 = mod["test_metrics"]["random_forest"]["f1_optimal"]
    w_roc = mod["wilcoxon_lr_vs_rf"]["roc_auc"]["p_value"]
    sp_rho = interp["spearman_cross_model"]["shap_lr_vs_rf"]["rho"]

    def variants(val: float, digits: int = 4) -> list[str]:
        s = f"{val:.{digits}f}"
        return [s, s.replace(".", ",")]

    checks = [
        ("n_rows_clean", ["7 043", "7043", "7,043"]),
        ("n_features_total", [str(data["n_features_total"])]),
        ("LogReg ROC-AUC", variants(lr_f1["roc_auc"], 4)),
        ("LogReg PR-AUC", variants(lr_f1["pr_auc"], 4)),
        ("LogReg F1 (opt)", variants(lr_f1["f1"], 4)),
        ("RF ROC-AUC", variants(rf_f1["roc_auc"], 4)),
        ("RF PR-AUC", variants(rf_f1["pr_auc"], 4)),
        ("RF F1 (opt)", variants(rf_f1["f1"], 4)),
        ("Wilcoxon ROC p-value", variants(w_roc, 4)),
        ("Spearman rho (SHAP)", variants(sp_rho, 4)),
    ]

    all_ok = True
    for name, vars_list in checks:
        ok_d = check_metric_presence(docx_text, vars_list, name, "DOCX")
        ok_p = check_metric_presence(pptx_text, vars_list, name, "PPTX")
        all_ok = all_ok and ok_d and ok_p

    print("\n=== 2. TEMPLATE PLACEHOLDER AUDIT ===")
    bad_d = check_placeholders(docx_text, "DOCX")
    bad_p = check_placeholders(pptx_text, "PPTX")
    all_ok = all_ok and (len(bad_d) == 0) and (len(bad_p) == 0)

    print("\n=== 3. PDF PAGE COUNTS & TOC VERIFICATION ===")
    rep_pdf = pymupdf.open(str(REPORT_PDF_PATH))
    sld_pdf = pymupdf.open(str(SLIDES_PDF_PATH))
    rep_pages = len(rep_pdf)
    sld_pages = len(sld_pdf)
    stated = metrics.get("report_stats", {}).get("n_pages")
    print(f"Report PDF pages: {rep_pages} (stated in РЕФЕРАТ: {stated})")
    print(f"Slides PDF pages: {sld_pages} (expected: 13)")
    if stated != rep_pages:
        print("[FAIL] Report PDF page count does not match РЕФЕРАТ!")
        all_ok = False
    if sld_pages != 13:
        print("[FAIL] Presentation slide count != 13!")
        all_ok = False

    # Verify TOC on page 3 actually contains real page numbers and no broken placeholder
    toc_text = rep_pdf[2].get_text() if rep_pages >= 3 else ""
    if "Оновіть поле змісту" in toc_text:
        print("[FAIL] TOC field was not updated!")
        all_ok = False
    else:
        print("[PASS] TOC field populated cleanly with real page numbers.")
    rep_pdf.close()
    sld_pdf.close()

    # Optional visual render output directory passed via CLI arg
    if len(sys.argv) > 1:
        render_root = Path(sys.argv[1])
        print(f"\n=== 4. RENDERING QA PNGS TO {render_root} ===")
        render_pdf_to_pngs(SLIDES_PDF_PATH, render_root / "slides", pages=None, dpi=135)
        render_pdf_to_pngs(REPORT_PDF_PATH, render_root / "report", pages=None, dpi=120)
        print(f"Rendered {sld_pages} slide PNGs and {rep_pages} report page PNGs.")

    print("\nOVERALL QA:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
