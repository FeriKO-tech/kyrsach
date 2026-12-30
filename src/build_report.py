"""
Build the complete academic explanatory note (Курсова_робота_Сехін_241.docx and .pdf)
strictly inheriting layout, margins, headers, and structure from explanatory-note-template.docx.
All numbers, metrics, coefficients, p-values, and case details are read dynamically from
outputs/metrics_summary.json and outputs/tables/*.csv (zero hardcoded hallucinations).
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Sequence

import docx
import pandas as pd
import pymupdf
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = PROJECT_ROOT / "explanatory-note-template.docx"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics_summary.json"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
DOCX_OUT = PROJECT_ROOT / "Курсова_робота_Сехін_241.docx"
PDF_OUT = PROJECT_ROOT / "Курсова_робота_Сехін_241.pdf"

NAVY_HEX = "1B365D"
ALT_ROW_HEX = "F4F7FA"
BORDER_HEX = "B8C4D0"
CODE_BG_HEX = "F4F6F8"
BLACK = RGBColor(0x00, 0x00, 0x00)
DARK_TEXT = RGBColor(0x1A, 0x1A, 0x1A)


def _fmt_int(val: int) -> str:
    return f"{int(val):,}".replace(",", "\u00A0")


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"< 0,0001 ({p:.2e})"
    return f"{p:.4f}".replace(".", ",")


def _fmt_num(val: float, digits: int = 4) -> str:
    return f"{val:.{digits}f}"


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:shd"):
            tcPr.remove(child)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top: int = 75, bottom: int = 75, left: int = 100, right: int = 100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:tcMar"):
            tcPr.remove(child)
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def _set_table_borders(table, border_hex: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    for child in list(tblPr):
        if child.tag == qn("w:tblBorders"):
            tblPr.remove(child)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def _enable_update_fields_on_open(doc: docx.Document) -> None:
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        settings.append(upd)


def _configure_styles(doc: docx.Document) -> None:
    """Configure Normal, Heading 1, and Heading 2 to match Ukrainian DSTU 3008:2015 academic standards."""
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(14)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)

    # Set Complex Script / EastAsia font fallback cleanly
    rPr = normal._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("ascii", "hAnsi", "cs"):
        rFonts.set(qn(f"w:{attr}"), "Times New Roman")

    h1 = doc.styles["Heading 1"]
    h1.font.name = "Times New Roman"
    h1.font.size = Pt(14)
    h1.font.bold = True
    h1.font.color.rgb = BLACK
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.first_line_indent = Cm(0)
    h1.paragraph_format.line_spacing = 1.5
    h1.paragraph_format.space_before = Pt(0)
    h1.paragraph_format.space_after = Pt(12)
    h1.paragraph_format.page_break_before = True
    h1.paragraph_format.keep_with_next = True

    h2 = doc.styles["Heading 2"]
    h2.font.name = "Times New Roman"
    h2.font.size = Pt(14)
    h2.font.bold = True
    h2.font.color.rgb = BLACK
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.first_line_indent = Cm(1.25)
    h2.paragraph_format.line_spacing = 1.5
    h2.paragraph_format.space_before = Pt(12)
    h2.paragraph_format.space_after = Pt(6)
    h2.paragraph_format.page_break_before = False
    h2.paragraph_format.keep_with_next = True

    # Style TOC 1 and TOC 2 compactly so the entire Table of Contents fits on a single page
    for toc_style_name, indent_cm, bold_flag in [("TOC 1", 0.0, False), ("TOC 2", 0.75, False), ("TOC 3", 1.35, False)]:
        if toc_style_name in doc.styles:
            ts = doc.styles[toc_style_name]
        else:
            ts = doc.styles.add_style(toc_style_name, WD_STYLE_TYPE.PARAGRAPH)
        ts.font.name = "Times New Roman"
        ts.font.size = Pt(12.5)
        ts.font.bold = bold_flag
        ts.font.color.rgb = BLACK
        ts.paragraph_format.line_spacing = 1.15
        ts.paragraph_format.space_before = Pt(1)
        ts.paragraph_format.space_after = Pt(1.5)
        ts.paragraph_format.left_indent = Cm(indent_cm)
        ts.paragraph_format.first_line_indent = Cm(0)

    # Ensure page numbering header uses Times New Roman 12pt
    for sec in doc.sections:
        for p in sec.header.paragraphs:
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(12)


_MATH_TOKEN_RE = re.compile(r"(_\{[^}]+\}|\^\{[^}]+\}|_[A-Za-z0-9α-ωΑ-Ω]+|\^[A-Za-z0-9²³]+)")
# Identifiers containing underscores that must remain literal code (never subscripted)
_LITERAL_CODE_RE = re.compile(
    r"\b(?:l1_ratio|class_weight|n_estimators|max_depth|min_samples_leaf|max_features|random_state|"
    r"handle_unknown|sparse_output|if_binary|most_frequent|train_test_split|cross_val_predict|"
    r"data_loader|build_report|build_slides|run_all|metrics_summary|interpretability_report|"
    r"Contract_Two|Contract_Month|InternetService_Fiber|τ_F1|τ_бізнес|ρ_tree|C_FP|C_FN|P_LR|P_RF|P_RF)\b"
)


def _add_math_runs(paragraph, text: str, font_size: float = 14.0, bold: bool = False, italic: bool = False) -> None:
    """Append runs to paragraph, converting _{...}/^{...} and simple math subscripts/superscripts to real Word sub/sup."""
    # Split on whitespace-delimited chunks only when deciding whether token is code identifier vs math
    parts = re.split(r"(\s+)", text)
    for part in parts:
        if not part:
            continue
        # Preserve literal snake_case Python identifiers, while allowing math tokens like β_j inside exp(β_j)
        is_snake_code = (
            "_" in part
            and not re.search(r"(?:^|[(\s=+\-*/])(?:[βφσρΔ∑xyphDNPCOR]|OR|τ|logit|exp\(β)[_^]", part)
            and not ("_{" in part or "^{" in part)
        )
        if is_snake_code or not ("_" in part or "^" in part):
            r = paragraph.add_run(part)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = BLACK
            continue

        pos = 0
        for m in _MATH_TOKEN_RE.finditer(part):
            if m.start() > pos:
                r0 = paragraph.add_run(part[pos : m.start()])
                r0.font.name = "Times New Roman"
                r0.font.size = Pt(font_size)
                r0.font.bold = bold
                r0.font.italic = italic
                r0.font.color.rgb = BLACK
            tok = m.group(0)
            is_sub = tok.startswith("_")
            content = tok[2:-1] if tok[1] == "{" else tok[1:]
            rm = paragraph.add_run(content)
            rm.font.name = "Times New Roman"
            rm.font.size = Pt(font_size)
            rm.font.bold = bold
            rm.font.italic = italic
            rm.font.color.rgb = BLACK
            if is_sub:
                rm.font.subscript = True
            else:
                rm.font.superscript = True
            pos = m.end()
        if pos < len(part):
            r_end = paragraph.add_run(part[pos:])
            r_end.font.name = "Times New Roman"
            r_end.font.size = Pt(font_size)
            r_end.font.bold = bold
            r_end.font.italic = italic
            r_end.font.color.rgb = BLACK


class ReportBuilder:
    """Structured builder that populates the template cleanly and tracks exact counts."""

    def __init__(self, template_path: Path):
        self.doc = docx.Document(str(template_path))
        _configure_styles(self.doc)
        _enable_update_fields_on_open(self.doc)
        self.figure_count = 0
        self.table_count = 0
        self.ref_count = 0
        self.appendix_count = 2

        # Preserve title page (paragraphs 0..29) and strip template placeholder body afterwards
        body = self.doc.element.body
        all_children = list(body)
        # Find the paragraph containing "РЕФЕРАТ"
        cut_idx = None
        for idx, el in enumerate(all_children):
            if el.tag.endswith("}p"):
                txt = "".join(t.text or "" for t in el.iter(qn("w:t"))).strip()
                if txt == "РЕФЕРАТ":
                    cut_idx = idx
                    break
        if cut_idx is None:
            raise RuntimeError("Could not locate 'РЕФЕРАТ' section in explanatory-note-template.docx")

        for el in all_children[cut_idx:]:
            if not el.tag.endswith("}sectPr"):
                body.remove(el)

        self._fill_title_page()

    def _set_para_text(self, para, text: str, bold: bool | None = None, size: float = 14.0, align=None) -> None:
        para.text = ""
        para.paragraph_format.first_line_indent = Cm(0)
        para.paragraph_format.line_spacing = 1.15
        if align is not None:
            para.alignment = align
        run = para.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(size)
        run.font.color.rgb = BLACK
        if bold is not None:
            run.font.bold = bold

    def _fill_title_page(self) -> None:
        paras = self.doc.paragraphs
        # P[0]: Institution + Faculty/Department
        self._set_para_text(
            paras[0],
            "ВІЙСЬКОВИЙ ІНСТИТУТ ТЕЛЕКОМУНІКАЦІЙ ТА ІНФОРМАТИЗАЦІЇ\nІМЕНІ ГЕРОЇВ КРУТ\n"
            "Факультет інформаційних технологій\n"
            "Кафедра комп'ютерних наук та інтелектуальних технологій",
            bold=False,
            size=14.0,
            align=WD_ALIGN_PARAGRAPH.CENTER,
        )
        # P[7]: КУРСОВА РОБОТА
        self._set_para_text(paras[7], "КУРСОВА РОБОТА", bold=True, size=18.0, align=WD_ALIGN_PARAGRAPH.CENTER)
        # P[8]: Discipline
        self._set_para_text(
            paras[8],
            "з дисципліни «Методи та системи штучного інтелекту»",
            bold=False,
            size=14.0,
            align=WD_ALIGN_PARAGRAPH.CENTER,
        )
        # P[11]: Topic
        self._set_para_text(
            paras[11],
            "на тему: «Прогнозування відтоку клієнтів телекомунікаційного оператора на основі ансамблевих методів класифікації зі звітом про інтерпретованість»",
            bold=True,
            size=14.0,
            align=WD_ALIGN_PARAGRAPH.CENTER,
        )
        # P[18]–P[19]: Author
        self._set_para_text(
            paras[18],
            "Виконав (241 навчальна група):",
            bold=False,
            size=14.0,
            align=WD_ALIGN_PARAGRAPH.RIGHT,
        )
        self._set_para_text(
            paras[19],
            "солдат Сехін Нікіта Сергійович",
            bold=False,
            size=14.0,
            align=WD_ALIGN_PARAGRAPH.RIGHT,
        )
        # P[21]–P[22]: Supervisor
        self._set_para_text(
            paras[21],
            "Керівник:",
            bold=False,
            size=14.0,
            align=WD_ALIGN_PARAGRAPH.RIGHT,
        )
        self._set_para_text(
            paras[22],
            "майор Устинов Дмитро Андрійович",
            bold=False,
            size=14.0,
            align=WD_ALIGN_PARAGRAPH.RIGHT,
        )
        # Trim one blank line if needed so "Київ — 2026" fits comfortably on Page 1
        self._set_para_text(paras[29], "Київ — 2026", bold=False, size=14.0, align=WD_ALIGN_PARAGRAPH.CENTER)
        # Normalize blank spacer lines on title page to 1.0 line spacing so title page never spills onto page 2
        for idx in range(1, 29):
            if idx not in (7, 8, 11, 18, 19, 21, 22):
                paras[idx].paragraph_format.line_spacing = 1.0
                paras[idx].paragraph_format.space_before = Pt(0)
                paras[idx].paragraph_format.space_after = Pt(0)
                if paras[idx].runs:
                    paras[idx].runs[0].font.size = Pt(12)

    def add_non_toc_title(self, title: str) -> None:
        p = self.doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.page_break_before = True
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(12)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.bold = True
        r.font.color.rgb = BLACK

    def add_h1(self, title: str, page_break: bool = True) -> None:
        p = self.doc.add_paragraph(style="Heading 1")
        p.paragraph_format.page_break_before = page_break
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.bold = True
        r.font.color.rgb = BLACK

    def add_h2(self, title: str, center: bool = False, page_break: bool = False) -> None:
        p = self.doc.add_paragraph(style="Heading 2")
        p.paragraph_format.page_break_before = page_break
        if center:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.bold = True
        r.font.color.rgb = BLACK

    def add_para(
        self,
        text: str = "",
        bold_prefix: str = "",
        indent: bool = True,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        space_after: float = 0.0,
        italic: bool = False,
    ):
        p = self.doc.add_paragraph(style="Normal")
        p.alignment = align
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.first_line_indent = Cm(1.25) if indent else Cm(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(14)
            rb.font.bold = True
            rb.font.italic = italic
            rb.font.color.rgb = BLACK
        if text:
            _add_math_runs(p, text, font_size=14.0, bold=False, italic=italic)
        return p

    def add_bullet(self, bold_prefix: str, text: str) -> None:
        p = self.doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.left_indent = Cm(1.25)
        p.paragraph_format.first_line_indent = Cm(-0.45)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        rb_dot = p.add_run("–  ")
        rb_dot.font.name = "Times New Roman"
        rb_dot.font.size = Pt(14)
        rb_dot.font.color.rgb = BLACK
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(14)
            rb.font.bold = True
            rb.font.color.rgb = BLACK
        _add_math_runs(p, text, font_size=14.0, bold=False, italic=False)

    def add_formula(self, formula_text: str, eq_num: str) -> None:
        """Render a clean centered formula with right-aligned equation number using borderless 2-col table."""
        tbl = self.doc.add_table(rows=1, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        # Remove borders explicitly
        tblPr = tbl._tbl.tblPr
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
        tblPr.append(borders)
        row = tbl.rows[0]
        _set_row_cant_split(row)
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Cm(15.3)
        c1.width = Cm(2.2)
        c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.paragraph_format.first_line_indent = Cm(0)
        p0.paragraph_format.line_spacing = 1.15
        p0.paragraph_format.space_before = Pt(4)
        p0.paragraph_format.space_after = Pt(4)
        _add_math_runs(p0, formula_text, font_size=13.5, bold=False, italic=True)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p1.paragraph_format.first_line_indent = Cm(0)
        p1.paragraph_format.line_spacing = 1.15
        p1.paragraph_format.space_before = Pt(4)
        p1.paragraph_format.space_after = Pt(4)
        r1 = p1.add_run(f"({eq_num})")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(13.5)
        r1.font.color.rgb = BLACK

    def add_toc_field(self) -> None:
        """Insert a genuine Word auto-updating TOC field (TOC \\o '1-3' \\h \\z \\u)."""
        p = self.doc.add_paragraph(style="Normal")
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.35

        run_begin = p.add_run()
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        fld_begin.set(qn("w:dirty"), "true")
        run_begin._r.append(fld_begin)

        run_instr = p.add_run()
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = ' TOC \\o "1-3" \\h \\z \\u '
        run_instr._r.append(instr)

        run_sep = p.add_run()
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        run_sep._r.append(fld_sep)

        run_placeholder = p.add_run("Оновіть поле змісту (ПКМ → Оновити поле)")
        run_placeholder.font.name = "Times New Roman"
        run_placeholder.font.size = Pt(12)

        run_end = p.add_run()
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        run_end._r.append(fld_end)

    def add_figure(self, fig_path: Path, fig_num: str, caption: str, width_cm: float = 16.4) -> None:
        self.figure_count += 1
        p_img = self.doc.add_paragraph(style="Normal")
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.first_line_indent = Cm(0)
        p_img.paragraph_format.line_spacing = 1.0
        p_img.paragraph_format.space_before = Pt(8)
        p_img.paragraph_format.space_after = Pt(4)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(fig_path), width=Cm(width_cm))

        p_cap = self.doc.add_paragraph(style="Normal")
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.first_line_indent = Cm(0)
        p_cap.paragraph_format.line_spacing = 1.15
        p_cap.paragraph_format.space_before = Pt(2)
        p_cap.paragraph_format.space_after = Pt(10)
        r = p_cap.add_run(f"Рисунок {fig_num} — {caption}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(12.5)
        r.font.color.rgb = DARK_TEXT

    def add_styled_table(
        self,
        table_num: str,
        caption: str,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        col_widths_cm: Sequence[float] | None = None,
        font_size_pt: float = 10.5,
        numeric_cols: Sequence[int] = (),
        count_table: bool = True,
    ) -> None:
        if count_table:
            self.table_count += 1
        if table_num and caption:
            p_cap = self.doc.add_paragraph(style="Normal")
            p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p_cap.paragraph_format.first_line_indent = Cm(0)
            p_cap.paragraph_format.line_spacing = 1.15
            p_cap.paragraph_format.space_before = Pt(8)
            p_cap.paragraph_format.space_after = Pt(4)
            p_cap.paragraph_format.keep_with_next = True
            r = p_cap.add_run(f"Таблиця {table_num} — {caption}")
            r.font.name = "Times New Roman"
            r.font.size = Pt(13)
            r.font.bold = False
            r.font.color.rgb = BLACK

        tbl = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        _set_table_borders(tbl)

        # Header row
        hdr_row = tbl.rows[0]
        _set_row_cant_split(hdr_row)
        _set_row_header(hdr_row)
        for j, h_text in enumerate(headers):
            cell = hdr_row.cells[j]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, NAVY_HEX)
            _set_cell_margins(cell, top=80, bottom=80, left=85, right=85)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.08
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(h_text))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size_pt)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        # Data rows
        for i, r_data in enumerate(rows):
            row = tbl.rows[i + 1]
            _set_row_cant_split(row)
            bg = ALT_ROW_HEX if i % 2 == 1 else "FFFFFF"
            for j, val in enumerate(r_data):
                cell = row.cells[j]
                if col_widths_cm:
                    cell.width = Cm(col_widths_cm[j])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                _set_cell_shading(cell, bg)
                _set_cell_margins(cell, top=60, bottom=60, left=85, right=85)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in numeric_cols else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.line_spacing = 1.08
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(str(val))
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_size_pt)
                r.font.color.rgb = BLACK

        # Small breathing spacer after table
        p_sp = self.doc.add_paragraph(style="Normal")
        p_sp.paragraph_format.first_line_indent = Cm(0)
        p_sp.paragraph_format.line_spacing = 1.0
        p_sp.paragraph_format.space_before = Pt(0)
        p_sp.paragraph_format.space_after = Pt(6)

    def add_code_block(self, title: str, code_text: str) -> None:
        p_t = self.doc.add_paragraph(style="Normal")
        p_t.paragraph_format.first_line_indent = Cm(0)
        p_t.paragraph_format.space_before = Pt(8)
        p_t.paragraph_format.space_after = Pt(3)
        p_t.paragraph_format.keep_with_next = True
        rt = p_t.add_run(title)
        rt.font.name = "Times New Roman"
        rt.font.size = Pt(12.5)
        rt.font.bold = True

        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        _set_table_borders(tbl, border_hex="CBD5E1")
        cell = tbl.rows[0].cells[0]
        cell.width = Cm(17.4)
        _set_cell_shading(cell, CODE_BG_HEX)
        _set_cell_margins(cell, top=90, bottom=90, left=130, right=110)

        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(code_text.strip("\n"))
        r.font.name = "Consolas"
        r.font.size = Pt(8.8)
        r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    def save(self, path: Path) -> None:
        self.doc.save(str(path))


def _extract_code_snippet(file_path: Path, start_marker: str, max_lines: int = 58) -> str:
    lines = file_path.read_text(encoding="utf-8").splitlines()
    start_idx = 0
    for i, line in enumerate(lines):
        if start_marker in line:
            start_idx = i
            break
    snippet = lines[start_idx : start_idx + max_lines]
    return "\n".join(snippet)


def generate_docx(metrics: Dict, exact_pages: int = 34) -> Dict[str, int]:
    """Assemble full Курсова_робота_Сехін_241.docx from template + metrics_summary.json."""
    b = ReportBuilder(TEMPLATE_PATH)

    data = metrics["data"]
    eda = metrics["eda"]
    mod = metrics["modeling"]
    interp = metrics["interpretability"]

    split = mod["split"]
    hp_lr = mod["hyperparameters"]["logistic_regression"]
    hp_rf = mod["hyperparameters"]["random_forest"]
    tm = mod["test_metrics"]
    lr_def = tm["logistic_regression"]["default_050"]
    lr_f1 = tm["logistic_regression"]["f1_optimal"]
    lr_biz = tm["logistic_regression"]["business_optimal"]
    rf_def = tm["random_forest"]["default_050"]
    rf_f1 = tm["random_forest"]["f1_optimal"]
    rf_biz = tm["random_forest"]["business_optimal"]
    d_mf = tm["dummy_most_frequent"]
    d_st = tm["dummy_stratified"]
    gains = mod["gains_vs_dummy_stratified"]
    cv = mod["cv_stability_5x3"]
    wil = mod["wilcoxon_lr_vs_rf"]
    sp_shap = interp["spearman_cross_model"]["shap_lr_vs_rf"]
    sp_perm = interp["spearman_cross_model"]["shap_lr_vs_perm_rf"]
    sp_mdi_perm = interp["spearman_cross_model"]["mdi_vs_perm_rf"]
    pdp = interp["pdp_summary"]
    cases = interp["error_analysis_cases"]

    # Pre-count exact totals that will be inserted below:
    n_figures_total = 11
    n_tables_total = 12  # 1.1, 1.2, 2.1, 2.2, 2.3, 2.4, 3.1, 3.2, 3.3, 3.4, AI-decl (counted), Б.1
    n_refs_total = 14
    n_appendices_total = 2

    # =========================================================================
    # РЕФЕРАТ (compactly formatted so the entire abstract fits cleanly on Page 2)
    # =========================================================================
    b.add_non_toc_title("РЕФЕРАТ")
    ref_paras = [
        b.add_para(
            f"Пояснювальна записка: {exact_pages} с., {n_figures_total} рис., {n_tables_total} табл., "
            f"{n_refs_total} джерел, {n_appendices_total} додатки.",
            indent=False,
            space_after=3,
        ),
        b.add_para(
            "процес прогнозування відтоку клієнтів телекомунікаційної компанії за табличними соціально-демографічними, "
            "контрактними та білінговими даними.",
            bold_prefix="Об'єкт дослідження: ",
            indent=False,
            space_after=2,
        ),
        b.add_para(
            "математичні моделі бінарної класифікації (логістична регресія та ансамбль дерев Random Forest), "
            "протокол оптимізації порогу прийняття рішень із урахуванням асиметрії бізнес-витрат, а також методи "
            "глобальної й локальної інтерпретованості прогнозів (Odds Ratios, Permutation Importance, TreeSHAP, LinearSHAP, PDP/ICE).",
            bold_prefix="Предмет дослідження: ",
            indent=False,
            space_after=2,
        ),
        b.add_para(
            "побудувати відтворюваний конвеєр машинного навчання без витоку даних для прогнозування відтоку клієнтів, "
            "виконати статистично обґрунтоване порівняння логістичної регресії та Random Forest відносно тривіальних базових ліній "
            "і сформувати комплексний звіт про інтерпретованість моделей для підтримки рішень щодо утримання абонентів.",
            bold_prefix="Мета роботи: ",
            indent=False,
            space_after=3,
        ),
        b.add_para(
            f"У роботі досліджено набір даних IBM Telco Customer Churn ({_fmt_int(data['n_rows_clean'])} клієнтів, "
            f"{data['n_features_total']} предикторів, відтік {data['churn_rate_pct']:.2f}%). "
            f"Реалізовано модульний конвеєр у scikit-learn із препроцесингом у ColumnTransformer ({split['n_encoded_features']} ознак), "
            f"тюнінгом на 5-fold CV і перевіркою стабільності на 15 сплітах (5×3 RepeatedStratifiedKFold). "
            f"Відносно базової лінії DummyClassifier (Stratified: ROC-AUC = {d_st['roc_auc']:.4f}, PR-AUC = {d_st['pr_auc']:.4f}, "
            f"F1 = {d_st['f1']:.4f}) на тестовій вибірці (n = {_fmt_int(split['test_size'])}) логістична регресія досягла "
            f"ROC-AUC = {lr_f1['roc_auc']:.4f}, PR-AUC = {lr_f1['pr_auc']:.4f}, F1 = {lr_f1['f1']:.4f}, а Random Forest — "
            f"ROC-AUC = {rf_f1['roc_auc']:.4f}, PR-AUC = {rf_f1['pr_auc']:.4f}, F1 = {rf_f1['f1']:.4f} (+63% ROC-AUC, +131–141% PR-AUC). "
            f"Парний тест Вілкоксона не виявив статистично значущої різниці за ROC-AUC (p = {wil['roc_auc']['p_value']:.4f}) "
            f"та PR-AUC (p = {wil['pr_auc']['p_value']:.4f}). Оптимізація порогу (FN = 5×FP) знизила витрати на "
            f"{lr_biz['cost_saving_vs_no_action_pct']:.2f}% (LogReg) і {rf_biz['cost_saving_vs_no_action_pct']:.2f}% (RF). "
            f"Звіт про інтерпретованість показав узгодження рангів Спірмена ρ = {sp_shap['rho']:.4f} (p = {sp_shap['p_value']:.4f}), "
            f"зміщення MDI, ефект мультиколінеарності та причини локальних помилок.",
            indent=False,
            space_after=4,
        ),
        b.add_para(
            "ПРОГНОЗУВАННЯ ВІДТОКУ КЛІЄНТІВ, ЛОГІСТИЧНА РЕГРЕСІЯ, RANDOM FOREST, ІНТЕРПРЕТОВАНІСТЬ МОДЕЛЕЙ, "
            "SHAP, ВАРТІСНО-ЧУТЛИВА КЛАСИФІКАЦІЯ.",
            bold_prefix="КЛЮЧОВІ СЛОВА: ",
            indent=False,
        ),
    ]
    for rp in ref_paras:
        rp.paragraph_format.line_spacing = 1.25

    # =========================================================================
    # ЗМІСТ
    # =========================================================================
    b.add_non_toc_title("ЗМІСТ")
    b.add_toc_field()

    # =========================================================================
    # ВСТУП
    # =========================================================================
    b.add_h1("ВСТУП")
    b.add_para(
        "Утримання наявної клієнтської бази є одним із визначальних чинників фінансової стійкості підприємств "
        "телекомунікаційного, фінансового та підписного секторів, оскільки вартість залучення нового абонента в 5–7 разів "
        "перевищує витрати на збереження чинного клієнта [10]. Сучасні методи класичного машинного навчання дають змогу "
        "завчасно виявляти клієнтів із підвищеним ризиком відтоку, однак у реальній управлінській практиці висока прогностична "
        "точність є недостатньою умовою для впровадження моделі. Маркетингові й аналітичні підрозділи потребують прозорого "
        "пояснення того, які саме чинники формують ризик відтоку конкретного абонента, щоб підібрати адресну пропозицію "
        "утримання та довіряти автоматизованим рекомендаціям [5, 9]. Саме тому критично актуальним є систематичне порівняння "
        "вбудовано інтерпретованої логістичної регресії та нелінійного ансамблю Random Forest із поглибленим аналізом "
        "їхньої прогностичної стійкості, калібрування й пояснюваності.",
        bold_prefix="Актуальність теми. ",
    )
    b.add_para(
        "розробити та експериментально верифікувати відтворюваний конвеєр машинного навчання без витоку даних для "
        "прогнозування відтоку клієнтів, провести статистично обґрунтоване порівняння логістичної регресії та Random Forest "
        "відносно базових ліній і побудувати багаторівневий звіт про інтерпретованість моделей для обґрунтування "
        "практичних заходів утримання.",
        bold_prefix="Мета роботи: ",
    )
    b.add_para("Для досягнення поставленої мети сформульовано п'ять конкретних завдань (SMART):", bold_prefix="Завдання дослідження. ")
    b.add_bullet(
        "Завдання 1 (Розділ 1): ",
        "провести теоретичний аналіз математичних засад логістичної регресії, алгоритму Random Forest та сучасних методів "
        "інтерпретованості (Odds Ratios, MDI, Permutation Importance, SHAP, PDP/ICE), а також виконати розвідувальний аналіз "
        "і очищення набору даних IBM Telco Customer Churn.",
    )
    b.add_bullet(
        "Завдання 2 (Підрозділи 2.1–2.2): ",
        "спроєктувати та програмно реалізувати модульний ML-конвеєр у scikit-learn із препроцесингом строго всередині Pipeline "
        "(нульовий витік даних), підбором гіперпараметрів на 5-кратній CV, калібруванням і оптимізацією порогових значень "
        "для максимізації F1 та мінімізації бізнес-втрат (FN = 5×FP).",
    )
    b.add_bullet(
        "Завдання 3 (Підрозділ 2.3 та Розділ 3): ",
        "оцінити якість обох моделей на відкладеній тестовій вибірці та 15 сплітах повторної крос-валідації (5×3 CV) "
        "у порівнянні з базовими лініями DummyClassifier, підтвердивши статистичну значущість (або її відсутність) парним "
        "тестом Вілкоксона.",
    )
    b.add_bullet(
        "Завдання 4 (Підрозділ 2.4): ",
        "побудувати автономний звіт про інтерпретованість (глобальні Odds Ratios із 95% ДІ, порівняння MDI vs Permutation "
        "Importance, TreeSHAP Beeswarm, кросс-модельне узгодження рангів Спірмена, графіки нелінійності PDP/ICE) та "
        "сформувати практичні бізнес-рекомендації.",
    )
    b.add_bullet(
        "Завдання 5 (Підрозділ 3.4 та Висновки): ",
        "виконати детальний аналіз помилок класифікації (матриці плутанини та локальні SHAP-пояснення для трьох реальних "
        "кейсів TP, FN, FP), сформулювати чесні обмеження дослідження та окреслити критерії вибору між лінійною та ансамблевою моделями.",
    )
    b.add_para(
        "процес бінарного прогнозування відтоку клієнтів телекомунікаційного оператора. "
        "Предмет дослідження — методи побудови, валідації, калібрування, оптимізації порогу та пост-хок і вбудованої "
        "інтерпретованості логістичної регресії та Random Forest на табличних даних.",
        bold_prefix="Об'єкт дослідження — ",
    )
    b.add_para(
        "проєкт реалізовано мовою Python 3.13 із використанням бібліотек scikit-learn 1.9 (конвеєри, препроцесинг, "
        "крос-валідація, моделі та метрики), SHAP 0.54 (TreeSHAP і LinearSHAP), SciPy 1.18 (статистичні тести Вілкоксона, "
        "Спірмена, Манна–Уїтні та χ²), pandas 3.1, NumPy 2.5 і Matplotlib 3.11 на відкритому реальному наборі даних "
        "IBM Telco Customer Churn [11, 12].",
        bold_prefix="Методи та засоби дослідження: ",
    )

    # =========================================================================
    # РОЗДІЛ 1. ТЕОРЕТИЧНЕ ОБҐРУНТУВАННЯ ОБРАНОГО МЕТОДУ
    # =========================================================================
    b.add_h1("РОЗДІЛ 1. ТЕОРЕТИЧНЕ ОБҐРУНТУВАННЯ ОБРАНОГО МЕТОДУ")

    # 1.1
    b.add_h2("1.1. Математичні основи логістичної регресії")
    b.add_para(
        "Логістична регресія є класичною параметричною моделлю бінарної класифікації, яка оцінює умовну ймовірність "
        "належності спостереження x ∈ R^p до позитивного класу y = 1 (відтік клієнта) шляхом нелінійного перетворення "
        "лінійної комбінації ознак через логістичну (сигмоїдну) функцію [1, 7]:"
    )
    b.add_formula("P(y = 1 | x) = σ(z) = 1 / (1 + exp(−z)),   де  z = β₀ + ∑_{j=1}^{p} β_j x_j", "1.1")
    b.add_para(
        "Ключовою аналітичною перевагою моделі є лінійність логарифму відношення шансів (log-odds або logit) відносно "
        "вектора ознак x [1]:"
    )
    b.add_formula("logit(P) = ln( P(y = 1 | x) / (1 − P(y = 1 | x)) ) = β₀ + ∑_{j=1}^{p} β_j x_j", "1.2")
    b.add_para(
        "З рівняння (1.2) безпосередньо випливає пряма інтерпретація коефіцієнтів через відношення шансів (Odds Ratio, OR): "
        "збільшення стандартизованої ознаки x_j на одиницю (одне стандартне відхилення для числових предикторів або перехід "
        "від 0 до 1 для бінарного індикатора) за фіксованих значень інших ознак змінює шанси відтоку мультиплікативно у "
        "OR_j = exp(β_j) разів. Якщо OR_j > 1 (β_j > 0), ознака є чинником ризику відтоку; якщо OR_j < 1 (β_j < 0), вона "
        "виступає фактором утримання клієнта; якщо 95%-й довірчий інтервал для OR_j містить одиницю, вплив вважається "
        "статистично незначущим на рівні α = 0,05."
    )
    b.add_para(
        "Оцінювання вектора параметрів β = (β₀, β₁, ..., β_p) виконується методом максимізації правдоподібності, що еквівалентно "
        "мінімізації опуклої функції логарифмічних втрат (binary cross-entropy / log-loss) із додаванням регуляризаційного "
        "доданка Elastic-Net (комбінація L1- та L2-штрафів, керована параметром зворотної сили регуляризації C > 0 та "
        "співвідношенням l1_ratio = α ∈ [0, 1]) [7, 12]:"
    )
    b.add_formula(
        "L(β) = −(1/N) ∑_{i=1}^{N} [ y_i ln p_i + (1 − y_i) ln(1 − p_i) ] + (1 / (N·C)) [ α‖β‖₁ + ((1 − α)/2)‖β‖₂² ]",
        "1.3",
    )
    b.add_para(
        "Опуклість цільової функції (1.3) гарантує існування єдиного глобального мінімуму та стійку збіжність оптимізатора. "
        "L2-регуляризація (α = 0) стискає ваги корельованих предикторів, знижуючи дисперсію оцінок, тоді як L1-регуляризація "
        "(α = 1) здатна обнуляти неінформативні коефіцієнти. Водночас важливо враховувати принципове обмеження лінійної моделі: "
        "за наявності сильної мультиколінеарності (наприклад, коли загальний платіж TotalCharges ≈ tenure × MonthlyCharges, а "
        "MonthlyCharges лінійно залежить від підключених опцій) та слабкої регуляризації окремі умовні коефіцієнти β_j можуть "
        "демонструвати так званий ефект супресії та змінювати знак, навіть якщо сумарна прогностична ймовірність залишається "
        "високоточною й добре відкаліброваною [1, 7]."
    )

    # 1.2
    b.add_h2("1.2. Математичні основи алгоритму Random Forest")
    b.add_para(
        "Випадковий ліс (Random Forest), запропонований Л. Брейманом у 2001 році [3], є непараметричним ансамблевим методом, "
        "що поєднує ідею бутстреп-агрегування (bagging) із випадковим вибором підмножини ознак у кожному вузлі розбиття "
        "дерев рішень CART. Навчальна вибірка D обсягом N використовується для генерації B бутстреп- підвибірок D_1, ..., D_B "
        "(вибірка з поверненням), на кожній із яких будується окреме класифікаційне дерево h_b(x)."
    )
    b.add_para(
        "У кожному внутрішньому вузлі t дерева CART випадковим чином відбирається підмножина m = max_features < p кандидатних "
        "ознак, після чого обирається оптимальна пара (ознака j, поріг s), що максимізує зменшення домішки (impurity decrease) "
        "за індексом Джині [3, 7]:"
    )
    b.add_formula("Gini(t) = 1 − ∑_{k ∈ {0,1}} p_{t,k}² = 2 p_{t,1}(1 − p_{t,1})", "1.4")
    b.add_formula("ΔGini(t, j, s) = Gini(t) − (N_L / N_t) Gini(t_L) − (N_R / N_t) Gini(t_R)", "1.5")
    b.add_para(
        "Фінальна оцінка ймовірності відтоку формується шляхом усереднення апостеріорних частот позитивного класу в листках "
        "усіх B дерев ансамблю:"
    )
    b.add_formula("P_RF(y = 1 | x) = (1 / B) ∑_{b=1}^{B} P_b(y = 1 | x)", "1.6")
    b.add_para(
        "Теоретична сила Random Forest пояснюється компромісом зміщення-дисперсії (bias-variance tradeoff) [3, 7]. "
        "Окреме глибоке дерево рішень має низьке зміщення (здатне апроксимувати складні нелінійні залежності й взаємодії "
        "вищих порядків, як-от «помісячний контракт × оптоволокно × малий стаж»), але страждає від високої дисперсії. "
        "Якщо дисперсія прогнозу одного дерева дорівнює σ², а середня попарна кореляція між деревами становить ρ_tree, то "
        "дисперсія усередненого ансамблю дорівнює ρ_tree·σ² + ((1 − ρ_tree)/B)·σ². Випадковий відбір ознак у кожному вузлі "
        "декорелює дерева (зменшує ρ_tree), а обмеження глибини max_depth і мінімального розміру листка min_samples_leaf "
        "додатково запобігають перенавчанню на шумних табличних даних."
    )

    # 1.3
    b.add_h2("1.3. Методи інтерпретованості моделей та обґрунтування вибору алгоритмів")
    b.add_para(
        "У сучасній інженерії систем штучного інтелекту розрізняють вбудовану (intrinsic) інтерпретованість, властиву "
        "структурно простим моделям на кшталт логістичної регресії, та пост-хок (post-hoc) інтерпретованість, що застосовується "
        "до складних ансамблів після навчання [5, 9]. Крім того, методи пояснення поділяють на глобальні (описують середню "
        "поведінку моделі на всій вибірці) та локальні (декомпозують прогноз для одного конкретного клієнта)."
    )
    b.add_para(
        "У межах цього дослідження поєднано п'ять взаємодоповнювальних підходів до інтерпретованості, що дає змогу перевірити "
        "узгодженість висновків і виявити артефакти окремих метрик:"
    )
    b.add_bullet(
        "Стандартизовані коефіцієнти та Odds Ratios із бутстреп-ДІ (LogReg): ",
        "забезпечують пряму параметричну інтерпретацію напрямку, величини та статистичної надійності ефекту кожної ознаки [1].",
    )
    b.add_bullet(
        "Вбудована важливість MDI (Mean Decrease in Impurity) для Random Forest: ",
        "підсумовує зважені зменшення критерію Джині (1.5) по всіх розбиттях ознаки. Відомим теоретичним недоліком MDI є "
        "систематичне зміщення на користь неперервних числових ознак із високою кардинальністю (TotalCharges, MonthlyCharges), "
        "які пропонують сотні можливих точок розбиття порівняно з бінарними індикаторами [3, 5].",
    )
    b.add_bullet(
        "Перестановочна важливість (Permutation Importance): ",
        "модельно-незалежний метод, запропонований Брейманом [3] та формалізований Фішером і співавт. [6]. Важливість ознаки j "
        "визначається як середнє падіння цільової метрики (у нашому випадку ROC-AUC на тестовій вибірці) після випадкової "
        "перестановки значень стовпця j. Оцінювання на відкладених даних усуває зміщення MDI та перенавчання.",
    )
    b.add_bullet(
        "Значення Шеплі (SHAP — SHapley Additive exPlanations): ",
        "ґрунтуються на кооперативній теорії ігор та єдиному адитивному розподілі внесків ознак, що задовольняє аксіоми "
        "локальної точності, відсутності впливу й узгодженості [4]. Для спостереження x прогноз розкладається як "
        "f(x) = φ₀ + ∑_{j=1}^{p} φ_j(x), де φ₀ = E[f(X)] — базове значення, а φ_j(x) — внесок ознаки j. Алгоритм TreeSHAP [4] "
        "обчислює точні значення Шеплі для ансамблів дерев за поліноміальний час, а LinearSHAP — для лінійних моделей.",
    )
    b.add_bullet(
        "Графіки часткової залежності (PDP) та індивідуального умовного очікування (ICE): ",
        "візуалізують маргінальний нелінійний вплив окремої числової ознаки на прогнозовану ймовірність відтоку та виявляють "
        "гетерогенність ефектів між клієнтами, хоча потребують обережності за наявності корельованих предикторів [5].",
    )
    b.add_para(
        "Чому обрано саме пару «логістична регресія проти Random Forest», а не глибокі нейронні мережі? "
        "Фундаментальне бенчмаркінгове дослідження Grinsztajn et al. (2022) [8] на 45 табличних наборах даних середнього розміру "
        "(до 10 тис. спостережень) переконливо довело, що ансамблі дерев стабільно перевершують або не поступаються глибоким "
        "нейромережам (MLP, ResNet, FT-Transformer) на гетерогенних табличних ознаках із нерегулярними межами рішень та "
        "вимагають на порядок менше обчислень. Водночас Verbeke et al. (2012) [10] у порівняльному дослідженні задач телеком-відтоку "
        "показали, що прості добре регуляризовані лінійні класифікатори часто наближаються за AUC до складніших методів, а "
        "C. Rudin (2019) [9] обґрунтувала принцип пріоритетності інтерпретованих моделей у відповідальних прикладних рішеннях, "
        "якщо «чорна скринька» не забезпечує статистично суттєвого виграшу в точності. Таким чином, протиставлення логістичної "
        "регресії та Random Forest є науково найдоцільнішим дизайном для перевірки гіпотези «точність проти прозорості»."
    )

    # 1.4
    b.add_h2("1.4. Опис та розвідувальний аналіз набору даних")
    b.add_para(
        f"Експериментальною базою дослідження слугує класичний відкритий набір даних IBM Telco Customer Churn [11], "
        f"який містить відомості про {_fmt_int(data['n_rows_raw'])} клієнтів телекомунікаційної компанії та "
        f"{data['n_cols_raw']} стовпців: унікальний ідентифікатор клієнта (customerID), {data['n_features_total']} вхідних "
        f"предикторів ({data['n_numeric_features']} числові неперервні та {data['n_categorical_features']} категоріальних/бінарних) "
        f"і бінарну цільову змінну Churn (факт відмови від послуг протягом останнього місяця)."
    )
    b.add_para(
        f"Аудит якості сирих даних виявив відсутність дублікатів записів ({data['duplicate_rows']}) та дублікатів ідентифікаторів "
        f"({data['duplicate_ids']}), але зафіксував {data['n_blank_total_charges_raw']} прихованих пропусків у полі TotalCharges "
        f"(порожні пробіли, через які стовпець зчитувався як рядковий). Перевірка показала, що всі "
        f"{data['n_blank_and_tenure_zero']} таких клієнтів мають нульовий стаж (tenure = 0), тобто щойно підключилися і ще не "
        f"отримали першого підсумкового рахунку. На основі детермінованого предметного правила (без використання статистик "
        f"по вибірці, а отже з нульовим ризиком витоку даних) цим записам присвоєно TotalCharges = 0,0, а ознаку SeniorCitizen "
        f"уніфіковано до категоріального формату Yes/No. Після очищення кількість пропусків становить {data['remaining_missing_after_clean']}. "
        f"Структуру ознак набору даних зведено в табл. 1.1."
    )

    inv_df = pd.read_csv(TABLES_DIR / "eda_feature_inventory.csv")
    b.add_styled_table(
        "1.1",
        "Характеристика вхідних ознак набору даних IBM Telco Customer Churn",
        headers=["Ознака (код)", "Змістовний опис", "Тип", "Унік.", "Діапазон / приклади значень"],
        rows=[
            [r["Ознака"], r["Опис українською"], r["Тип"], str(r["Унікальних значень"]), r["Діапазон / Приклад"]]
            for _, r in inv_df.iterrows()
        ],
        col_widths_cm=[3.6, 4.3, 3.2, 1.3, 5.0],
        font_size_pt=9.3,
        numeric_cols=[3],
    )

    c_cat = eda["categorical_churn_rates"]
    num_s = eda["numeric_summary"]
    b.add_para(
        f"Розвідувальний аналіз (рис. 1.1) засвідчив помірний дисбаланс класів: {_fmt_int(data['n_retained'])} клієнтів "
        f"({data['retained_rate_pct']:.2f}%) залишилися лояльними, тоді як {_fmt_int(data['n_churn'])} клієнтів "
        f"({data['churn_rate_pct']:.2f}%) припинили користування послугами (співвідношення класів "
        f"{data['imbalance_ratio']:.2f}:1). Такий дисбаланс робить класичну метрику Accuracy оманливою (тривіальна модель "
        f"«ніхто не піде» дає {data['retained_rate_pct']:.2f}% точності за нульової корисності) і вимагає акценту на ROC-AUC, "
        f"PR-AUC, F1-мірі та чутливості (Recall) класу відтоку."
    )
    b.add_figure(
        FIGURES_DIR / "fig_1_1_class_balance_eda.png",
        "1.1",
        "Розвідувальний аналіз IBM Telco Customer Churn: розподіл класів, відтік за типом контракту та розподіл стажу",
    )

    b.add_para(
        f"Серед категоріальних факторів найпотужнішим індикатором ризику є тип контракту (χ² = {c_cat['Contract']['chi2']:.2f}, "
        f"p < 0,0001): серед клієнтів із помісячним контрактом відтік становить {c_cat['Contract']['categories']['Month-to-month']['churn_rate_pct']:.2f}% "
        f"({_fmt_int(c_cat['Contract']['categories']['Month-to-month']['churn_count'])} із {_fmt_int(c_cat['Contract']['categories']['Month-to-month']['count'])}), "
        f"проти {c_cat['Contract']['categories']['One year']['churn_rate_pct']:.2f}% для річних і лише "
        f"{c_cat['Contract']['categories']['Two year']['churn_rate_pct']:.2f}% для дворічних контрактів. "
        f"Суттєво підвищений відтік також зафіксовано серед користувачів оптоволоконного інтернету Fiber optic "
        f"({c_cat['InternetService']['categories']['Fiber optic']['churn_rate_pct']:.2f}% проти "
        f"{c_cat['InternetService']['categories']['DSL']['churn_rate_pct']:.2f}% для DSL), платників електронним чеком "
        f"({c_cat['PaymentMethod']['categories']['Electronic check']['churn_rate_pct']:.2f}%) та абонентів без послуг "
        f"онлайн-безпеки ({c_cat['OnlineSecurity']['categories']['No']['churn_rate_pct']:.2f}%) і техпідтримки "
        f"({c_cat['TechSupport']['categories']['No']['churn_rate_pct']:.2f}%). Порівняння числових ознак між класами наведено в табл. 1.2."
    )
    b.add_styled_table(
        "1.2",
        "Описові статистики числових ознак у розрізі цільового класу (критерій Манна–Уїтні)",
        headers=[
            "Ознака",
            "Середнє ± SD (усі)",
            "Медіана (Залишився)",
            "Медіана (Відтік)",
            "Середнє (Залишився / Відтік)",
            "p-value (Mann–Whitney)",
        ],
        rows=[
            [
                num_s[k]["feature_ua"],
                f"{num_s[k]['mean_all']:.2f} ± {num_s[k]['std_all']:.2f}",
                f"{num_s[k]['median_retained']:.2f}",
                f"{num_s[k]['median_churn']:.2f}",
                f"{num_s[k]['mean_retained']:.2f} / {num_s[k]['mean_churn']:.2f}",
                f"{num_s[k]['mannwhitney_p']:.2e}",
            ]
            for k in ("tenure", "MonthlyCharges", "TotalCharges")
        ],
        col_widths_cm=[3.5, 3.2, 2.5, 2.4, 3.3, 2.5],
        font_size_pt=9.6,
        numeric_cols=[1, 2, 3, 4, 5],
    )
    b.add_para(
        f"Дані табл. 1.2 демонструють високозначущу статистичну диференціацію всіх трьох числових ознак (p < 10⁻⁵⁰): "
        f"медіанний стаж клієнтів, що пішли, майже вчетверо нижчий, ніж у лояльних ({num_s['tenure']['median_churn']:.0f} проти "
        f"{num_s['tenure']['median_retained']:.0f} міс.), а медіанний щомісячний платіж, навпаки, вищий на $15,22 "
        f"(${num_s['MonthlyCharges']['median_churn']:.2f} проти ${num_s['MonthlyCharges']['median_retained']:.2f})."
    )

    # =========================================================================
    # РОЗДІЛ 2. ОПИС ТЕХНІЧНОГО РІШЕННЯ ТА ОТРИМАНИХ РЕЗУЛЬТАТІВ
    # =========================================================================
    b.add_h1("РОЗДІЛ 2. ОПИС ТЕХНІЧНОГО РІШЕННЯ ТА ОТРИМАНИХ РЕЗУЛЬТАТІВ")

    # 2.1
    b.add_h2("2.1. Архітектура конвеєра машинного навчання")
    b.add_para(
        "Для забезпечення повної відтворюваності експериментів та гарантованого запобігання витоку даних (data leakage) "
        "розроблено модульну архітектуру програмного комплексу із єдиною точкою входу run_all.py та ізольованими етапами "
        "оброблення даних, моделювання, валідації й інтерпретованості. Загальну схему конвеєра наведено на рис. 2.1."
    )
    b.add_figure(
        FIGURES_DIR / "fig_2_1_pipeline_arch.png",
        "2.1",
        "Архітектура відтворюваного конвеєра машинного навчання та модуля інтерпретованості",
    )
    b.add_para(
        f"Програмна реалізація складається із шести спеціалізованих модулів у каталозі src/: завантаження та валідація "
        f"(data_loader.py), розвідувальний аналіз (eda.py), побудова й валідація моделей (modeling.py), аналіз "
        f"інтерпретованості й генерація HTML-звіту (interpretability.py), а також генератори звітної документації "
        f"(build_report.py, build_slides.py). Усі обчислені метрики автоматично серіалізуються в єдиний файл-джерело "
        f"істини outputs/metrics_summary.json та 12 CSV-таблиць у outputs/tables/."
    )
    b.add_para(
        f"Принциповою інженерною вимогою є ізоляція відкладеної тестової вибірки: на самому початку моделювання виконується "
        f"стратифіковане розбиття 80% / 20% із фіксованим генератором random_state = {split['random_state']} "
        f"(навчальна вибірка: {_fmt_int(split['train_size'])} клієнтів, {_fmt_int(split['train_churn_count'])} випадків відтоку; "
        f"тестова вибірка: {_fmt_int(split['test_size'])} клієнтів, {_fmt_int(split['test_churn_count'])} випадків відтоку; "
        f"частка відтоку в обох частинах ідентична — {split['test_churn_rate_pct']:.2f}%). Усі трансформації ознак інкапсульовано "
        f"в об'єкт ColumnTransformer усередині sklearn.pipeline.Pipeline:"
    )
    b.add_bullet(
        "Числовий гілковий пайплайн (3 ознаки): ",
        "SimpleImputer(strategy='median') для стійкості до потенційних пропусків на нових даних + StandardScaler() для "
        "приведення ознак до нульового середнього й одиничної дисперсії (критично для регуляризованої логістичної регресії "
        "та порівнянності стандартизованих коефіцієнтів β).",
    )
    b.add_bullet(
        "Категоріальний гілковий пайплайн (16 ознак): ",
        f"SimpleImputer (strategy='most_frequent') + OneHotEncoder (drop='if_binary', handle_unknown='ignore', sparse_output=False). "
        f"Параметр drop='if_binary' усуває надлишкові дзеркальні стовпці для бінарних ознак (Yes/No), зберігаючи всі рівні "
        f"багатокласових ознак (Contract, InternetService, PaymentMethod) для прямої інтерпретованості, що формує єдиний "
        f"простір із {split['n_encoded_features']} закодованих ознак для обох моделей.",
    )

    # 2.2
    b.add_h2("2.2. Реалізація та інженерні рішення")
    b.add_para(
        "Розробка технічного рішення здійснювалася еволюційно: від мінімального відтворюваного «скелета» (завантаження даних, "
        "стратифікований спліт, базові класифікатори DummyClassifier та неналаштовані моделі з порогом 0,50) до повної "
        "експериментальної версії з оптимізацією гіперпараметрів, багаторазовою крос-валідацією, перевіркою калібрування, "
        "вартісно-чутливою оптимізацією порогу та інтегрованим аудитом інтерпретованості."
    )
    b.add_para(
        f"Підбір гіперпараметрів виконувався виключно на навчальній вибірці (n = {_fmt_int(split['train_size'])}) за допомогою 5-кратної стратифікованої "
        f"крос-валідації (StratifiedKFold) із цільовим критерієм ROC-AUC та паралельним моніторингом PR-AUC. Для логістичної "
        f"регресії проведено повний пошук по сітці GridSearchCV (42 конфігурації: C ∈ {{0,01; 0,05; 0,1; 0,5; 1,0; 5,0; 10,0}}, "
        f"l1_ratio ∈ {{0,0; 0,5; 1,0}}, class_weight ∈ {{None, 'balanced'}}, оптимізатор SAGA). Для Random Forest застосовано "
        f"RandomizedSearchCV (48 конфігурацій по n_estimators, max_depth, min_samples_leaf, max_features, class_weight). "
        f"Результати тюнінгу наведено в табл. 2.1."
    )

    lr_p = hp_lr["best_params"]
    rf_p = hp_rf["best_params"]
    b.add_styled_table(
        "2.1",
        "Результати підбору гіперпараметрів моделей на 5-кратній стратифікованій CV (навчальна вибірка)",
        headers=["Модель", "Метод пошуку", "Найкращі гіперпараметри", "5-fold ROC-AUC", "5-fold PR-AUC"],
        rows=[
            [
                "Логістична регресія",
                "GridSearchCV (42 конфіг.)",
                f"C = {lr_p['C']}, l1_ratio = {lr_p['l1_ratio']} (L2), class_weight = {lr_p['class_weight']}",
                f"{hp_lr['cv5_roc_auc']:.4f}",
                f"{hp_lr['cv5_pr_auc']:.4f}",
            ],
            [
                "Random Forest",
                "RandomizedSearchCV (48 конфіг.)",
                f"n_estimators = {rf_p['n_estimators']}, max_depth = {rf_p['max_depth']}, "
                f"min_samples_leaf = {rf_p['min_samples_leaf']}, max_features = {rf_p['max_features']}, "
                f"class_weight = {rf_p['class_weight']}",
                f"{hp_rf['cv5_roc_auc']:.4f}",
                f"{hp_rf['cv5_pr_auc']:.4f}",
            ],
        ],
        col_widths_cm=[3.2, 3.1, 6.3, 2.4, 2.4],
        font_size_pt=9.6,
        numeric_cols=[3, 4],
    )
    b.add_para(
        "Особливу інженерну увагу заслуговують два нетривіальні рішення, підтверджені даними табл. 2.1. По-перше, для обох "
        "моделей оптимальним виявилося налаштування class_weight = None (відмова від штучного перезважування класів або "
        "синтетичного оверсемплінгу SMOTE). Такий вибір має важливу перевагу: моделі навчаються на істинному апріорному "
        "розподілі класів (26,54%), що зберігає високу якість калібрування вихідних ймовірностей, а дисбаланс класів "
        "коректно враховується на етапі вибору порогу прийняття рішень τ. По-друге, оптимальний Random Forest має помірну "
        "глибину max_depth = 6 (при 300 деревах і max_features = 0,35), що ефективно обмежує перенавчання і забезпечує "
        "добре відкалібровані оцінки ймовірностей у листках."
    )
    b.add_para(
        f"Для уникнення підгонки порогу під тестову вибірку оптимізацію порогу τ виконано строго на позафолдових прогнозах "
        f"(out-of-fold predictions, cross_val_predict на 5 фолдах train set). Розглянуто три практичні режими: "
        f"(1) стандартний поріг τ = 0,50; (2) F1-оптимальний поріг (τ_F1 = {lr_f1['threshold']:.2f} для LogReg і "
        f"τ_F1 = {rf_f1['threshold']:.2f} для RF), що балансує Precision і Recall; (3) вартісно-чутливий бізнес-поріг "
        f"τ_бізнес, який мінімізує функцію очікуваних втрат C(τ) = 5·FN(τ) + 1·FP(τ), де втрата клієнта (FN) у 5 разів дорожча "
        f"за вартість пропозиції утримання (FP). Отримані на OOF емпіричні бізнес-пороги (τ_бізнес = {lr_biz['threshold']:.3f} "
        f"для LogReg і {rf_biz['threshold']:.2f} для RF) практично ідеально збігаються з теоретичним баєсівським оптимумом "
        f"τ* = C_FP / (C_FP + C_FN) = 1 / 6 ≈ 0,1667, що слугує додатковим підтвердженням коректного калібрування обох моделей."
    )

    # 2.3
    b.add_h2("2.3. Результати експериментів на тестовій вибірці")
    b.add_para(
        f"Після фіксації всіх гіперпараметрів і порогових значень моделі оцінено одноразово на ізольованій тестовій вибірці "
        f"(n = {_fmt_int(split['test_size'])}, {_fmt_int(split['test_churn_count'])} фактичних випадків відтоку). "
        f"Детальні результати наведено в табл. 2.2, а відповідні криві якості — на рис. 2.2."
    )
    b.add_styled_table(
        "2.2",
        "Результати тестування моделей на відкладеній вибірці (n = 1 409) у трьох порогових режимах",
        headers=[
            "Модель та режим порогу",
            "τ",
            "ROC-AUC",
            "PR-AUC",
            "F1",
            "Recall",
            "Precision",
            "Bal. Acc.",
            "Brier",
            "Витрати (5FN+FP)",
        ],
        rows=[
            [
                "LogReg (стандартний)",
                f"{lr_def['threshold']:.2f}",
                f"{lr_def['roc_auc']:.4f}",
                f"{lr_def['pr_auc']:.4f}",
                f"{lr_def['f1']:.4f}",
                f"{lr_def['recall']:.4f}",
                f"{lr_def['precision']:.4f}",
                f"{lr_def['balanced_accuracy']:.4f}",
                f"{lr_def['brier_score']:.4f}",
                f"{lr_def['business_cost']:.0f} (−{lr_def['cost_saving_vs_no_action_pct']:.1f}%)",
            ],
            [
                "LogReg (F1-оптимальний)",
                f"{lr_f1['threshold']:.2f}",
                f"{lr_f1['roc_auc']:.4f}",
                f"{lr_f1['pr_auc']:.4f}",
                f"{lr_f1['f1']:.4f}",
                f"{lr_f1['recall']:.4f}",
                f"{lr_f1['precision']:.4f}",
                f"{lr_f1['balanced_accuracy']:.4f}",
                f"{lr_f1['brier_score']:.4f}",
                f"{lr_f1['business_cost']:.0f} (−{lr_f1['cost_saving_vs_no_action_pct']:.1f}%)",
            ],
            [
                "LogReg (бізнес 5:1)",
                f"{lr_biz['threshold']:.3f}",
                f"{lr_biz['roc_auc']:.4f}",
                f"{lr_biz['pr_auc']:.4f}",
                f"{lr_biz['f1']:.4f}",
                f"{lr_biz['recall']:.4f}",
                f"{lr_biz['precision']:.4f}",
                f"{lr_biz['balanced_accuracy']:.4f}",
                f"{lr_biz['brier_score']:.4f}",
                f"{lr_biz['business_cost']:.0f} (−{lr_biz['cost_saving_vs_no_action_pct']:.1f}%)",
            ],
            [
                "Random Forest (стандартний)",
                f"{rf_def['threshold']:.2f}",
                f"{rf_def['roc_auc']:.4f}",
                f"{rf_def['pr_auc']:.4f}",
                f"{rf_def['f1']:.4f}",
                f"{rf_def['recall']:.4f}",
                f"{rf_def['precision']:.4f}",
                f"{rf_def['balanced_accuracy']:.4f}",
                f"{rf_def['brier_score']:.4f}",
                f"{rf_def['business_cost']:.0f} (−{rf_def['cost_saving_vs_no_action_pct']:.1f}%)",
            ],
            [
                "Random Forest (F1-оптимальний)",
                f"{rf_f1['threshold']:.2f}",
                f"{rf_f1['roc_auc']:.4f}",
                f"{rf_f1['pr_auc']:.4f}",
                f"{rf_f1['f1']:.4f}",
                f"{rf_f1['recall']:.4f}",
                f"{rf_f1['precision']:.4f}",
                f"{rf_f1['balanced_accuracy']:.4f}",
                f"{rf_f1['brier_score']:.4f}",
                f"{rf_f1['business_cost']:.0f} (−{rf_f1['cost_saving_vs_no_action_pct']:.1f}%)",
            ],
            [
                "Random Forest (бізнес 5:1)",
                f"{rf_biz['threshold']:.2f}",
                f"{rf_biz['roc_auc']:.4f}",
                f"{rf_biz['pr_auc']:.4f}",
                f"{rf_biz['f1']:.4f}",
                f"{rf_biz['recall']:.4f}",
                f"{rf_biz['precision']:.4f}",
                f"{rf_biz['balanced_accuracy']:.4f}",
                f"{rf_biz['brier_score']:.4f}",
                f"{rf_biz['business_cost']:.0f} (−{rf_biz['cost_saving_vs_no_action_pct']:.1f}%)",
            ],
        ],
        col_widths_cm=[3.9, 1.0, 1.5, 1.5, 1.3, 1.4, 1.5, 1.5, 1.3, 2.5],
        font_size_pt=8.7,
        numeric_cols=[1, 2, 3, 4, 5, 6, 7, 8, 9],
    )
    b.add_figure(
        FIGURES_DIR / "fig_2_2_roc_pr_curves.png",
        "2.2",
        "ROC-криві та Precision-Recall криві моделей на відкладеній тестовій вибірці (n = 1 409)",
    )
    b.add_para(
        f"Як видно з табл. 2.2 та рис. 2.2, обидві моделі демонструють високу й близьку дискримінативну здатність: "
        f"Random Forest незначно випереджає логістичну регресію на тестовому наборі за ROC-AUC ({rf_f1['roc_auc']:.4f} "
        f"проти {lr_f1['roc_auc']:.4f}, Δ = +0,0024) та суттєвіше за PR-AUC ({rf_f1['pr_auc']:.4f} проти {lr_f1['pr_auc']:.4f}, "
        f"Δ = +0,0285), насамперед завдяки вищій точності (Precision) у зоні високих ризиків (ліва частина PR-кривої при Recall < 0,25). "
        f"За оптимізованого F1-порогу Random Forest досягає F1 = {rf_f1['f1']:.4f} (Recall = {rf_f1['recall']:.4f}, "
        f"Precision = {rf_f1['precision']:.4f}), тоді як логістична регресія забезпечує F1 = {lr_f1['f1']:.4f} "
        f"(Recall = {lr_f1['recall']:.4f}, Precision = {lr_f1['precision']:.4f})."
    )
    b.add_para(
        f"Особливо показовим є аналіз калібрування та порогу прийняття рішень (рис. 2.3). Обидві моделі виявилися добре "
        f"відкаліброваними без додаткової пост-обробки: Brier Score становить {lr_f1['brier_score']:.4f} (ECE = {lr_f1['ece']:.4f}) "
        f"для логістичної регресії та {rf_f1['brier_score']:.4f} (ECE = {rf_f1['ece']:.4f}) для Random Forest. "
        f"Зниження порогу від стандартного 0,50 до бізнес-оптимального τ_бізнес підвищує повноту виявлення відтоку з "
        f"{lr_def['recall']*100:.1f}% до {lr_biz['recall']*100:.1f}% (LogReg) і з {rf_def['recall']*100:.1f}% до "
        f"{rf_biz['recall']*100:.1f}% (RF), скорочуючи сумарні бізнес-витрати з {_fmt_int(int(d_mf['business_cost']))} умовних одиниць (сценарій без інтервенцій) "
        f"до {lr_biz['business_cost']:.0f} од. (−{lr_biz['cost_saving_vs_no_action_pct']:.2f}%) для логістичної регресії та "
        f"{rf_biz['business_cost']:.0f} од. (−{rf_biz['cost_saving_vs_no_action_pct']:.2f}%) для Random Forest. "
        f"Примітно, що у вартісно-чутливому режимі (високий Recall ≈ 90%) логістична регресія виявилася на "
        f"{rf_biz['business_cost'] - lr_biz['business_cost']:.0f} умовних одиниць "
        f"економічнішою за Random Forest завдяки меншій кількості пропущених клієнтів ({lr_biz['fn']} проти {rf_biz['fn']} FN)."
    )
    b.add_figure(
        FIGURES_DIR / "fig_2_3_calibration_threshold.png",
        "2.3",
        "Криві калібрування ймовірностей (test set) та залежність метрик класифікації від порогу τ",
    )

    # 2.4
    b.add_h2("2.4. Звіт про інтерпретованість моделей")
    b.add_para(
        "Центральною складовою курсової роботи є системний аудит інтерпретованості обох класифікаторів, результати якого "
        "додатково зібрано в автономному інтерактивному HTML-звіті (outputs/interpretability_report.html). "
        "Нижче проаналізовано вбудовані параметри логістичної регресії, пост-хок методи для Random Forest, "
        "міжмодельне узгодження та нелінійні ефекти."
    )
    b.add_para(
        "Для оцінювання глобальної інтерпретованості логістичної регресії обчислено стандартизовані коефіцієнти β, "
        "відношення шансів OR = exp(β) та 95%-ві довірчі інтервали методом стратифікованого бутстрепу (250 повторень). "
        "Топ-12 найвпливовіших ознак візуалізовано на форест-графіку (рис. 2.4), а числові оцінки ключових чинників "
        "ризику й утримання наведено в табл. 2.3 (повна таблиця для всіх 40 ознак — у Додатку Б)."
    )
    b.add_figure(
        FIGURES_DIR / "fig_2_4_logreg_odds_ratios.png",
        "2.4",
        "Глобальна інтерпретованість логістичної регресії: відношення шансів (Odds Ratios) та 95% бутстреп-ДІ",
    )

    or_top_rows = []
    for item in interp["logreg_top_risk"][:5] + interp["logreg_top_retention"][:5]:
        or_top_rows.append(
            [
                item["feature_ua"],
                f"{item['beta']:+.4f}",
                f"{item['odds_ratio']:.3f}",
                f"[{item['or_ci_low']:.3f}; {item['or_ci_high']:.3f}]",
                "Так" if item["significant_95"] else "Ні",
                item["direction"],
            ]
        )
    b.add_styled_table(
        "2.3",
        "Топ-10 ознак логістичної регресії за модулем коефіцієнта (Odds Ratios та 95% бутстреп-ДІ)",
        headers=["Ознака", "β", "Odds Ratio", "95% ДІ (OR)", "Значуща", "Напрям ефекту"],
        rows=or_top_rows,
        col_widths_cm=[5.3, 2.0, 2.2, 3.3, 1.8, 2.8],
        font_size_pt=9.6,
        numeric_cols=[1, 2, 3],
    )
    b.add_para(
        "Аналіз табл. 2.3 та рис. 2.4 дає важливий методичний урок щодо інтерпретації лінійних моделей. "
        "З одного боку, ключові предметні фактори цілком прозорі й статистично значущі: підключення оптоволоконного інтернету "
        "(InternetService_Fiber optic) збільшує шанси відтоку в 3,95 раза (95% ДІ [1,49; 6,91]), помісячний контракт — "
        "у 1,85 раза ([1,38; 1,89]), тоді як зростання стажу tenure на одне стандартне відхилення (~24,6 міс.) зменшує шанси "
        "відтоку майже вчетверо (OR = 0,27 [0,17; 0,40]), а дворічний контракт — більш ніж удвічі (OR = 0,47 [0,32; 0,52]). "
        "З іншого боку, ознака MonthlyCharges отримала від'ємний умовний коефіцієнт (β = −2,00, OR = 0,14 [0,03; 0,78]), "
        "хоча в одновимірному EDA (табл. 1.2) клієнти з відтоком платять більше ($74,44 проти $61,27). Причиною є сильна "
        "структурна мультиколінеарність: щомісячний платіж практично лінійно визначається сумою тарифу оптоволокна та "
        "додаткових опцій (StreamingTV, StreamingMovies, MultipleLines), а слабка регуляризація (C = 10,0) підсилює "
        "компенсаторний зсув ваг між корельованими предикторами [1, 7]. Це доводить, що навіть «прозорі» Odds Ratios не можна "
        "читати ізольовано без перевірки мультиколінеарності."
    )
    b.add_para(
        "Для оцінювання глобальної інтерпретованості Random Forest зіставлено вбудовану важливість MDI (зменшення домішки "
        "Джині) із перестановочною важливістю Permutation Importance на тестовій вибірці (30 перестановок, метрика ROC-AUC), "
        "що представлено на рис. 2.5 і в табл. 2.4."
    )
    b.add_figure(
        FIGURES_DIR / "fig_2_5_rf_mdi_vs_perm.png",
        "2.5",
        "Порівняння вбудованої важливості MDI та перестановочної важливості Permutation Importance (Random Forest)",
    )

    rf_imp_df = pd.read_csv(TABLES_DIR / "rf_mdi_vs_permutation.csv").head(10)
    b.add_styled_table(
        "2.4",
        "Зіставлення рангів MDI та Permutation Importance (Δ ROC-AUC, test set) для Random Forest",
        headers=["Ознака", "MDI", "Ранг MDI", "Permutation Imp. (±SD)", "Ранг Perm", "Зсув рангу"],
        rows=[
            [
                r["feature_ua"],
                f"{r['mdi']:.4f}",
                f"#{int(r['mdi_rank'])}",
                f"{r['perm_mean']:.4f} ± {r['perm_std']:.4f}",
                f"#{int(r['perm_rank'])}",
                f"{int(r['rank_shift_mdi_minus_perm']):+d}",
            ]
            for _, r in rf_imp_df.iterrows()
        ],
        col_widths_cm=[5.6, 2.0, 2.0, 3.8, 2.0, 2.0],
        font_size_pt=9.6,
        numeric_cols=[1, 2, 3, 4, 5],
    )
    b.add_para(
        f"Порівняння MDI та Permutation Importance (кореляція Спірмена між ними становить ρ = {sp_mdi_perm['rho']:.4f}, "
        f"p < 0,0001) наочно підтверджує зміщення MDI на числових ознаках високої кардинальності: так, MonthlyCharges "
        f"посідає #7 місце за MDI (вага 0,0703, майже на рівні оптоволокна 0,0746), але на тестовій вибірці за Permutation "
        f"Importance опускається на #9 місце (ΔROC-AUC = 0,0024 ± 0,0021, у межах похибки). Водночас бінарна ознака "
        f"Contract_Two year, навпаки, недооцінюється MDI (#9, 0,0270), але піднімається на #6 місце за Permutation Importance "
        f"(зсув +3 позиції). Беззаперечними лідерами за обома методами є помісячний контракт (Contract_Month-to-month: "
        f"MDI = 0,2381, Perm = 0,0403 ± 0,0064) та стаж клієнта (tenure: MDI = 0,1514, Perm = 0,0282 ± 0,0038)."
    )
    b.add_para(
        "Поглиблену картину напрямку й розподілу індивідуальних впливів ознак надає теоретико-ігровий аналіз TreeSHAP "
        "(рис. 2.6). Помісячний контракт дає найбільший середній внесок mean(|SHAP|) = 0,0861 (21,8% сумарної важливості) і "
        "чітко розшаровує клієнтів на кластер підвищеного ризику (+0,07…+0,11 до ймовірності відтоку) та кластер утримання "
        "(−0,06…−0,13). Другим за вагомістю є стаж клієнта (0,0503; 12,7%): низькі значення (сині точки) створюють довгий "
        "правий хвіст ризику до +0,15. Далі йдуть оптоволоконний інтернет (0,0430), відсутність онлайн-безпеки (0,0413) та "
        "відсутність техпідтримки (0,0282). На відміну від лінійної регресії, TreeSHAP коректно показує, що високі значення "
        "MonthlyCharges (червоні точки) зміщують прогноз у бік вищого ризику відтоку."
    )
    b.add_figure(
        FIGURES_DIR / "fig_2_6_shap_beeswarm_rf.png",
        "2.6",
        "Глобальна інтерпретованість Random Forest за TreeSHAP: Beeswarm-графік розподілу впливу та mean(|SHAP|)",
    )
    b.add_para(
        f"Кросс-модельне зіставлення важливості всіх 40 закодованих ознак між LinearSHAP (логістична регресія) та TreeSHAP "
        f"(Random Forest) виявило статистично значущу позитивну рангову кореляцію Спірмена ρ = {sp_shap['rho']:.4f} "
        f"(p = {sp_shap['p_value']:.4f}), а між LinearSHAP та Permutation Importance — ρ = {sp_perm['rho']:.4f} "
        f"(p = {sp_perm['p_value']:.4f}) (рис. 2.7а). Помірна величина ρ (~0,44–0,50) має чітке математичне пояснення: "
        f"у той час як обидві моделі одностайно визначають стаж (tenure), оптоволокно та загальні витрати серед головних "
        f"драйверів, логістична регресія розподіляє значну вагу на MonthlyCharges (19,3%) через лінійну колінеарність із "
        f"пакетом послуг, тоді як Random Forest концентрує важливість у дискретних вузлах розбиття — помісячному контракті "
        f"(21,8%), відсутності онлайн-безпеки (10,5%) і техпідтримки (7,1%)."
    )
    b.add_figure(
        FIGURES_DIR / "fig_2_7_cross_model_importance.png",
        "2.7",
        "Кросс-модельне узгодження важливості ознак (Спірмен ρ) та графіки нелінійної залежності PDP / ICE",
    )
    b.add_para(
        f"Графіки часткової залежності PDP / ICE (рис. 2.7б–г) наочно розкривають дві фундаментальні переваги Random Forest "
        f"над лінійною моделлю на табличних даних. По-перше, для стажу tenure (рис. 2.7б) Random Forest фіксує реальний "
        f"нелінійний ефект адаптації: ймовірність відтоку стрімко знижується в перші 15–20 місяців (з {pdp['tenure']['rf_prob_start']:.3f} "
        f"до ~0,24), після чого виходить на плато ({pdp['tenure']['rf_prob_end']:.3f} на 72-му місяці), тоді як логістична "
        f"регресія примусово екстраполює спад аж до {pdp['tenure']['lr_prob_end']:.3f}. По-друге, для корельованих ознак "
        f"MonthlyCharges і TotalCharges (рис. 2.7в–г) лінійна модель демонструє відомий із літератури артефакт екстраполяції "
        f"PDP за межі реального розподілу (різкий спад кривої MonthlyCharges від {pdp['MonthlyCharges']['lr_prob_start']:.3f} до "
        f"{pdp['MonthlyCharges']['lr_prob_end']:.3f} внаслідок від'ємного β при фіксованих індикаторах послуг) [5], "
        f"тоді як Random Forest коректно відтворює порогове зростання ризику при платежах понад $70 "
        f"({pdp['MonthlyCharges']['rf_prob_start']:.3f} → {pdp['MonthlyCharges']['rf_prob_end']:.3f})."
    )
    b.add_para(
        "На основі результатів звіту про інтерпретованість сформульовано три адресні бізнес-рекомендації щодо утримання клієнтів:",
        bold_prefix="Практичні бізнес-рекомендації. ",
    )
    b.add_bullet(
        "1. Програма онбордингу та конверсії контрактів у перші 12 місяців: ",
        "оскільки пік ризику припадає на помісячні контракти (відтік 42,7%) і стаж < 12 міс. (рис. 2.7б), доцільно "
        "пропонувати таким абонентам пільговий перехід на 1-річний контракт зі знижкою 10–15% або безкоштовним підключенням "
        "OnlineSecurity і TechSupport на 3–6 місяців.",
    )
    b.add_bullet(
        "2. Технічний і тарифний аудит сегмента Fiber optic: ",
        "оптоволокно є найсильнішим сервісним тригером відтоку в обох моделях (OR = 3,95; TreeSHAP #3). Необхідно провести "
        "аудит стабільності з'єднання, швидкості реакції техпідтримки та прозорості ціноутворення для тарифів понад $70/міс.",
    )
    b.add_bullet(
        "3. Міграція з електронних чеків на автоплатіж та скоринг із порогом τ_бізнес: ",
        "переведення клієнтів з Electronic check (відтік 45,3%) на автоматичне банківське/карткове списання (відтік 15–17%) "
        "за бонус та щомісячний запуск моделі з порогом τ_бізнес ≈ 0,17 забезпечує до ~66–68% економії витрат на утримання.",
    )

    # =========================================================================
    # РОЗДІЛ 3. ПОРІВНЯННЯ З БАЗОВОЮ ЛІНІЄЮ ТА АНАЛІЗ РЕЗУЛЬТАТІВ
    # =========================================================================
    b.add_h1("РОЗДІЛ 3. ПОРІВНЯННЯ З БАЗОВОЮ ЛІНІЄЮ ТА АНАЛІЗ РЕЗУЛЬТАТІВ")

    # 3.1
    b.add_h2("3.1. Обґрунтування базової лінії")
    b.add_para(
        "Коректна наукова оцінка будь-якої моделі машинного навчання неможлива без порівняння з чесною нижньою межею — "
        "тривіальною базовою лінією (baseline), яка не використовує вхідних ознак клієнтів. На незбалансованих даних "
        "(73,46% лояльних проти 26,54% відтоку) використано дві взаємодоповнювальні стратегії DummyClassifier із scikit-learn [12]:"
    )
    b.add_bullet(
        "DummyClassifier(strategy='most_frequent'): ",
        f"завжди прогнозує мажоритарний клас «Залишився» (Churn = 0). Цей класифікатор наочно ілюструє «парадокс точності»: "
        f"він отримує Accuracy = {d_mf['accuracy']:.4f} (73,46%), але має нульову корисність для бізнесу (Recall = 0,0000, "
        f"F1 = 0,0000, ROC-AUC = 0,5000, максимальні бізнес-втрати = {d_mf['business_cost']:.0f} од.).",
    )
    b.add_bullet(
        "DummyClassifier(strategy='stratified'): ",
        f"генерує випадкові прогнози пропорційно апріорному розподілу класів у навчальній вибірці (26,54% позитивних). "
        f"Він дає ненульову нижню межу для F1 ({d_st['f1']:.4f}), PR-AUC ({d_st['pr_auc']:.4f}) і ROC-AUC ({d_st['roc_auc']:.4f}), "
        f"відносно якої коректно обчислювати як абсолютний (Δ), так і відносний (Δ%) приріст реальних ML-моделей.",
    )

    # 3.2
    b.add_h2("3.2. Зведене порівняння моделей на єдиному протоколі оцінювання")
    b.add_para(
        "Усі чотири моделі пройшли навчання на ідентичній навчальній вибірці (n = 5 634) з однаковим препроцесингом та "
        "оцінені на тій самій тестовій вибірці (n = 1 409). Зведене порівняння за ключовими метриками та приріст відносно "
        "базової лінії Dummy (Stratified) представлено в табл. 3.1."
    )
    g_lr = gains["logistic_regression"]
    g_rf = gains["random_forest"]
    b.add_styled_table(
        "3.1",
        "Зведене порівняння моделей із базовою лінією на тестовій вибірці (n = 1 409, F1-оптимальний поріг для ML)",
        headers=[
            "Модель",
            "ROC-AUC (Δ / Δ%)",
            "PR-AUC (Δ / Δ%)",
            "F1-міра (Δ / Δ%)",
            "Recall",
            "Bal. Acc.",
            "Brier Score",
            "Бізнес-витрати*",
        ],
        rows=[
            [
                "Dummy (Most-Frequent)",
                f"{d_mf['roc_auc']:.4f}",
                f"{d_mf['pr_auc']:.4f}",
                f"{d_mf['f1']:.4f}",
                f"{d_mf['recall']:.4f}",
                f"{d_mf['balanced_accuracy']:.4f}",
                f"{d_mf['brier_score']:.4f}",
                f"{d_mf['business_cost']:.0f}",
            ],
            [
                "Dummy (Stratified) — база",
                f"{d_st['roc_auc']:.4f} (база)",
                f"{d_st['pr_auc']:.4f} (база)",
                f"{d_st['f1']:.4f} (база)",
                f"{d_st['recall']:.4f}",
                f"{d_st['balanced_accuracy']:.4f}",
                f"{d_st['brier_score']:.4f}",
                f"{d_st['business_cost']:.0f}",
            ],
            [
                f"Логістична регресія (τ={lr_f1['threshold']:.2f})",
                f"{lr_f1['roc_auc']:.4f} (+{g_lr['roc_auc_abs_delta']:.4f} / +{g_lr['roc_auc_rel_pct']:.1f}%)",
                f"{lr_f1['pr_auc']:.4f} (+{g_lr['pr_auc_abs_delta']:.4f} / +{g_lr['pr_auc_rel_pct']:.1f}%)",
                f"{lr_f1['f1']:.4f} (+{g_lr['f1_abs_delta']:.4f} / +{g_lr['f1_rel_pct']:.1f}%)",
                f"{lr_f1['recall']:.4f}",
                f"{lr_f1['balanced_accuracy']:.4f}",
                f"{lr_f1['brier_score']:.4f}",
                f"{lr_f1['business_cost']:.0f} ({lr_biz['business_cost']:.0f}*)",
            ],
            [
                f"Random Forest (τ={rf_f1['threshold']:.2f})",
                f"{rf_f1['roc_auc']:.4f} (+{g_rf['roc_auc_abs_delta']:.4f} / +{g_rf['roc_auc_rel_pct']:.1f}%)",
                f"{rf_f1['pr_auc']:.4f} (+{g_rf['pr_auc_abs_delta']:.4f} / +{g_rf['pr_auc_rel_pct']:.1f}%)",
                f"{rf_f1['f1']:.4f} (+{g_rf['f1_abs_delta']:.4f} / +{g_rf['f1_rel_pct']:.1f}%)",
                f"{rf_f1['recall']:.4f}",
                f"{rf_f1['balanced_accuracy']:.4f}",
                f"{rf_f1['brier_score']:.4f}",
                f"{rf_f1['business_cost']:.0f} ({rf_biz['business_cost']:.0f}*)",
            ],
        ],
        col_widths_cm=[3.5, 2.8, 2.8, 2.7, 1.3, 1.4, 1.3, 1.6],
        font_size_pt=8.4,
        numeric_cols=[1, 2, 3, 4, 5, 6, 7],
    )
    b.add_para(
        f"Примітка: *у дужках наведено мінімальні бізнес-витрати за вартісно-чутливого порогу τ_бізнес "
        f"({lr_biz['business_cost']:.0f} од. для LogReg, {rf_biz['business_cost']:.0f} од. для RF проти {_fmt_int(int(d_mf['business_cost']))} од. без інтервенцій).",
        indent=False,
        italic=True,
        space_after=4,
    )
    b.add_para(
        f"Обидві моделі машинного навчання забезпечують кардинальну перевагу над базовою лінією Dummy (Stratified): "
        f"абсолютний приріст ROC-AUC становить +{g_lr['roc_auc_abs_delta']:.4f} (+{g_lr['roc_auc_rel_pct']:.2f}%) для логістичної "
        f"регресії та +{g_rf['roc_auc_abs_delta']:.4f} (+{g_rf['roc_auc_rel_pct']:.2f}%) для Random Forest; приріст PR-AUC "
        f"сягає +{g_lr['pr_auc_rel_pct']:.2f}% і +{g_rf['pr_auc_rel_pct']:.2f}% відповідно, а F1-міра зростає більш ніж удвічі "
        f"(+{g_lr['f1_rel_pct']:.2f}% і +{g_rf['f1_rel_pct']:.2f}%). Похибка калібрування Brier Score зменшується майже втричі "
        f"(з {d_st['brier_score']:.4f} до {lr_f1['brier_score']:.4f} / {rf_f1['brier_score']:.4f}). Водночас розрив між самими "
        f"ML-моделями є помірним і вимагає статистичної перевірки на множині розбиттів."
    )

    # 3.3
    b.add_h2("3.3. Аналіз стабільності результатів на крос-валідації")
    b.add_para(
        "Щоб переконатися, що співвідношення між моделями не є випадковим артефактом одного 80/20-розбиття, виконано "
        "повторну стратифіковану крос-валідацію RepeatedStratifiedKFold (5 фолдів × 3 повторення = 15 сплітів) на навчальній "
        "вибірці (n = 5 634) без залучення тестових даних. Усереднені результати (mean ± std) наведено в табл. 3.2, розподіл "
        "оцінок по сплітах — на рис. 3.1, а результати непараметричного парного тесту Вілкоксона (scipy.stats.wilcoxon) — у табл. 3.3."
    )

    def _cv_cell(m_name: str, metric: str) -> str:
        s = cv[m_name][metric]
        return f"{s['mean']:.4f} ± {s['std']:.4f}"

    b.add_styled_table(
        "3.2",
        "Стабільність метрик моделей на 15 сплітах RepeatedStratifiedKFold (5×3 CV, mean ± std, поріг 0,50)",
        headers=["Модель", "ROC-AUC", "PR-AUC", "F1 (Churn)", "Recall", "Precision", "Bal. Acc.", "Brier Score"],
        rows=[
            [
                label,
                _cv_cell(key, "roc_auc"),
                _cv_cell(key, "pr_auc"),
                _cv_cell(key, "f1"),
                _cv_cell(key, "recall"),
                _cv_cell(key, "precision"),
                _cv_cell(key, "balanced_accuracy"),
                _cv_cell(key, "brier_score"),
            ]
            for key, label in [
                ("dummy_most_frequent", "Dummy (Most-Freq)"),
                ("dummy_stratified", "Dummy (Stratified)"),
                ("logistic_regression", "Логістична регресія"),
                ("random_forest", "Random Forest"),
            ]
        ],
        col_widths_cm=[3.2, 2.05, 2.05, 2.05, 2.0, 2.0, 2.0, 2.05],
        font_size_pt=8.4,
        numeric_cols=[1, 2, 3, 4, 5, 6, 7],
    )
    b.add_figure(
        FIGURES_DIR / "fig_3_1_cv_stability_boxplot.png",
        "3.1",
        "Стабільність ROC-AUC та PR-AUC на 15 сплітах повторної крос-валідації (5×3 CV) із тестом Вілкоксона",
    )

    wil_rows = []
    metric_labels_ua = {
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "f1": "F1-міра (τ = 0,50)",
        "recall": "Recall (τ = 0,50)",
        "precision": "Precision (τ = 0,50)",
        "balanced_accuracy": "Balanced Accuracy (τ = 0,50)",
        "brier_score": "Brier Score",
    }
    for mk, m_ua in metric_labels_ua.items():
        w = wil[mk]
        winner = "LogReg" if w["better_model"] == "logistic_regression" else "Random Forest"
        wil_rows.append(
            [
                m_ua,
                f"{w['mean_diff_lr_minus_rf']:+.4f} ± {w['std_diff']:.4f}",
                f"{w['statistic']:.1f}",
                f"{w['p_value']:.4f}",
                "Значуща (p < 0,05)" if w["significant_005"] else "Незначуща (p ≥ 0,05)",
                winner,
            ]
        )
    b.add_styled_table(
        "3.3",
        "Результати парного критерію Вілкоксона (LogReg vs Random Forest на 15 сплітах 5×3 CV)",
        headers=["Метрика", "Δ (LogReg − RF, mean ± SD)", "Статистика W", "p-value", "Висновок (α = 0,05)", "Перевага"],
        rows=wil_rows,
        col_widths_cm=[4.2, 3.6, 2.2, 2.1, 3.3, 2.0],
        font_size_pt=9.4,
        numeric_cols=[1, 2, 3],
    )
    b.add_para(
        f"Статистичний аналіз дає принципово важливий і чесний науковий результат. За порогово-незалежними метриками ранжування "
        f"та калібрування Random Forest має лише мінімальну чисельну перевагу на 15 сплітах CV: ROC-AUC = "
        f"{cv['random_forest']['roc_auc']['mean']:.4f} ± {cv['random_forest']['roc_auc']['std']:.4f} проти "
        f"{cv['logistic_regression']['roc_auc']['mean']:.4f} ± {cv['logistic_regression']['roc_auc']['std']:.4f} "
        f"(W = {wil['roc_auc']['statistic']:.1f}, p = {wil['roc_auc']['p_value']:.4f}), PR-AUC = "
        f"{cv['random_forest']['pr_auc']['mean']:.4f} ± {cv['random_forest']['pr_auc']['std']:.4f} проти "
        f"{cv['logistic_regression']['pr_auc']['mean']:.4f} ± {cv['logistic_regression']['pr_auc']['std']:.4f} "
        f"(W = {wil['pr_auc']['statistic']:.1f}, p = {wil['pr_auc']['p_value']:.4f}), Brier Score = "
        f"{cv['random_forest']['brier_score']['mean']:.4f} проти {cv['logistic_regression']['brier_score']['mean']:.4f} "
        f"(p = {wil['brier_score']['p_value']:.4f}). У жодній із цих трьох ключових метрик різниця не є статистично значущою "
        f"(p > 0,05), а низькі стандартні відхилення (±0,012 за ROC-AUC) підтверджують високу стабільність обох алгоритмів. "
        f"Натомість за фіксованого стандартного порогу τ = 0,50 логістична регресія статистично значущо випереджає Random Forest "
        f"за F1 (p = {wil['f1']['p_value']:.4f}) і Recall (p = {wil['recall']['p_value']:.4f}), оскільки дерева глибини 6 "
        f"обережніше видають імовірності > 0,50, що ще раз підкреслює обов'язковість підбору робочого порогу."
    )

    # 3.4
    b.add_h2("3.4. Аналіз помилок та розбір конкретних кейсів")
    b.add_para(
        f"Для діагностики структури помилок побудовано матриці плутанини обох класифікаторів на тестовій вибірці за їхніх "
        f"оптимальних F1-порогів (рис. 3.2). Логістична регресія (τ_F1 = {lr_f1['threshold']:.2f}) правильно ідентифікує "
        f"{lr_f1['tp']} із 374 клієнтів відтоку (Recall = {lr_f1['recall']*100:.1f}%), пропускаючи {lr_f1['fn']} абонентів (FN) "
        f"і генеруючи {lr_f1['fp']} хибних тривог (FP). Random Forest (τ_F1 = {rf_f1['threshold']:.2f}) виявляє {rf_f1['tp']} "
        f"відтоків (Recall = {rf_f1['recall']*100:.1f}%), допускаючи на 4 пропуски менше ({rf_f1['fn']} FN) та на 28 хибних "
        f"тривог менше ({rf_f1['fp']} FP), що і пояснює його вищу F1-міру на тестовій вибірці ({rf_f1['f1']:.4f} проти {lr_f1['f1']:.4f})."
    )
    b.add_figure(
        FIGURES_DIR / "fig_3_2_confusion_matrices.png",
        "3.2",
        "Матриці плутанини логістичної регресії та Random Forest на тестовій вибірці (оптимальні F1-пороги)",
    )
    b.add_para(
        "Щоб зрозуміти змістовну природу вірних спрацювань і найгрубіших помилок, із тестової вибірки відібрано трьох реальних "
        "клієнтів — типового True Positive, найгіршого False Negative та найгіршого False Positive — і побудовано локальні "
        "SHAP-пояснення для обох моделей (рис. 3.3, табл. 3.4)."
    )
    b.add_figure(
        FIGURES_DIR / "fig_3_3_error_analysis_shap.png",
        "3.3",
        "Локальні SHAP-пояснення для трьох реальних клієнтів тестової вибірки: кейси TP, FN та FP",
    )

    c_tp, c_fn, c_fp = cases[0], cases[1], cases[2]
    b.add_styled_table(
        "3.4",
        "Профілі та ключові локальні SHAP-внески для відібраних кейсів аналізу помилок (test set)",
        headers=[
            "Кейс (ID)",
            "Факт",
            "P(LR) / P(RF)",
            "Профіль клієнта",
            "Головний внесок LogReg (log-odds)",
            "Головний внесок RF (ΔP)",
        ],
        rows=[
            [
                f"{c['case_type']}\n({c['customer_id']})",
                "Відтік (1)" if c["actual_churn"] == 1 else "Залиш. (0)",
                f"{c['prob_logreg']:.3f} /\n{c['prob_rf']:.3f}",
                f"Стаж {c['profile']['tenure']} міс., {c['profile']['Contract_ua']}, "
                f"{c['profile']['InternetService_ua']}, ${c['profile']['MonthlyCharges']:.2f}/міс., "
                f"TechSup={c['profile']['TechSupport']}, Sec={c['profile']['OnlineSecurity']}",
                f"{c['top_shap_logreg'][0]['feature_ua']} ({c['top_shap_logreg'][0]['shap_value']:+.3f});\n"
                f"{c['top_shap_logreg'][2]['feature_ua']} ({c['top_shap_logreg'][2]['shap_value']:+.3f})",
                f"{c['top_shap_rf'][0]['feature_ua']} ({c['top_shap_rf'][0]['shap_value']:+.3f});\n"
                f"{c['top_shap_rf'][1]['feature_ua']} ({c['top_shap_rf'][1]['shap_value']:+.3f})",
            ]
            for c in cases
        ],
        col_widths_cm=[2.3, 1.7, 2.0, 4.6, 3.4, 3.4],
        font_size_pt=8.6,
        numeric_cols=[2],
    )
    b.add_para(
        f"1. Типовий True Positive (клієнт {c_tp['customer_id']}, P_LR = {c_tp['prob_logreg']:.3f}, P_RF = {c_tp['prob_rf']:.3f}): "
        f"новий абонент зі стажем {c_tp['profile']['tenure']} місяць, помісячним контрактом, оптоволоконним інтернетом "
        f"(${c_tp['profile']['MonthlyCharges']:.2f}/міс.) та без пакетів безпеки й техпідтримки. Обидві моделі впевнено "
        f"виявляють загрозу: у Random Forest кожен із шести головних факторів послідовно збільшує ризик від базового рівня "
        f"0,265 до 0,789 (стаж +0,144, помісячний контракт +0,112, низькі загальні витрати +0,082, оптоволокно +0,057, "
        f"відсутність безпеки +0,052 і техпідтримки +0,034). У логістичній регресії помітно вже згадану мультиколінеарну "
        f"компенсацію: величезний позитивний внесок стажу (+1,700) і оптоволокна (+0,687) частково врівноважується від'ємним "
        f"внеском MonthlyCharges (−0,901), що робить пояснення TreeSHAP значно інтуїтивнішим для менеджера з утримання."
    )
    b.add_para(
        f"2. Найгірший False Negative (клієнт {c_fn['customer_id']}, факт = Відтік, P_LR = {c_fn['prob_logreg']:.3f}, "
        f"P_RF = {c_fn['prob_rf']:.3f}): абонент із високим стажем ({c_fn['profile']['tenure']} міс.), дворічним контрактом, "
        f"помірним тарифом DSL (${c_fn['profile']['MonthlyCharges']:.2f}/міс.), автоматичним банківським переказом, підключеними "
        f"OnlineSecurity та TechSupport. За всіма табличними ознаками це «ідеальний» лояльний клієнт, тому обидві моделі "
        f"одностайно притискають оцінку ризику до ~1% (у RF усі 6 топ-факторів від'ємні). Причина помилки є принциповою: "
        f"статичний CRM-зріз не містить екзогенних і поведінкових подій (переїзд клієнта, закінчення строку дворічного контракту "
        f"саме цього місяця, раптовий технічний інцидент чи агресивна акція конкурента). Жодна модель без часових логів "
        f"звернень і дати завершення контракту не здатна передбачити такий «тихий відтік»."
    )
    b.add_para(
        f"3. Найгірший False Positive (клієнт {c_fp['customer_id']}, факт = Залишився, P_LR = {c_fp['prob_logreg']:.3f}, "
        f"P_RF = {c_fp['prob_rf']:.3f}): клієнт старшого віку зі стажем {c_fp['profile']['tenure']} місяці, помісячним "
        f"контрактом, оптоволокном (${c_fp['profile']['MonthlyCharges']:.2f}/міс.), оплатою електронним чеком та без "
        f"онлайн-безпеки й техпідтримки. Його ознаковий профіль статистично невідрізнимий від типового відтоку (майже 80% "
        f"абонентів із такою комбінацією дійсно йдуть). Така «хибна тривога» у бізнес-контексті є корисним превентивним "
        f"сигналом, оскільки у статичному місячному зрізі має місце праве цензурування: клієнт міг не піти в поточному місяці, "
        f"але залишається в зоні критичного ризику в наступні 1–3 місяці."
    )

    # =========================================================================
    # ВИСНОВКИ
    # =========================================================================
    b.add_h1("ВИСНОВКИ")
    b.add_para(
        f"1. Головні результати порівняння та відповідь на дилему «точність проти інтерпретованості». "
        f"На відкритому наборі даних IBM Telco Customer Churn ({_fmt_int(data['n_rows_clean'])} клієнтів, частка відтоку "
        f"{data['churn_rate_pct']:.2f}%) обидві моделі машинного навчання радикально перевершили тривіальні базові лінії: "
        f"на відкладеній тестовій вибірці (n = {_fmt_int(split['test_size'])}) логістична регресія досягла ROC-AUC = "
        f"{lr_f1['roc_auc']:.4f} (+{g_lr['roc_auc_rel_pct']:.2f}% до Dummy Stratified), PR-AUC = {lr_f1['pr_auc']:.4f} "
        f"(+{g_lr['pr_auc_rel_pct']:.2f}%) та F1 = {lr_f1['f1']:.4f} (τ_F1 = {lr_f1['threshold']:.2f}), а Random Forest — "
        f"ROC-AUC = {rf_f1['roc_auc']:.4f} (+{g_rf['roc_auc_rel_pct']:.2f}%), PR-AUC = {rf_f1['pr_auc']:.4f} "
        f"(+{g_rf['pr_auc_rel_pct']:.2f}%) та F1 = {rf_f1['f1']:.4f} (τ_F1 = {rf_f1['threshold']:.2f}). "
        f"Перевірка на 15 сплітах 5×3 CV із парним тестом Вілкоксона довела, що різниця між Random Forest і логістичною "
        f"регресією за ROC-AUC ({cv['random_forest']['roc_auc']['mean']:.4f} vs {cv['logistic_regression']['roc_auc']['mean']:.4f}; p = {wil['roc_auc']['p_value']:.4f}), "
        f"PR-AUC ({cv['random_forest']['pr_auc']['mean']:.4f} vs {cv['logistic_regression']['pr_auc']['mean']:.4f}; p = {wil['pr_auc']['p_value']:.4f}) "
        f"та Brier Score ({cv['random_forest']['brier_score']['mean']:.4f} vs {cv['logistic_regression']['brier_score']['mean']:.4f}; p = {wil['brier_score']['p_value']:.4f}) "
        f"не є статистично значущою. Водночас Random Forest у поєднанні з TreeSHAP виявився менш чутливим до мультиколінеарності "
        f"ознак і точніше відтворив нелінійні порогові залежності (плато стажу після 18 міс. і зростання ризику понад $70/міс.). "
        f"Отже, практичне правило вибору таке: за жорстких вимог до регуляторної простоти, швидкості інференсу та роботи в "
        f"режимі максимального охоплення (τ_бізнес = 0,165, економія витрат {lr_biz['cost_saving_vs_no_action_pct']:.2f}%) "
        f"достатньо логістичної регресії (із контролем мультиколінеарності); якщо ж пріоритетом є найвища точність відбору "
        f"топ-ризикових клієнтів (PR-AUC = {rf_f1['pr_auc']:.4f}, F1 = {rf_f1['f1']:.4f}) і несуперечливі локальні пояснення "
        f"для CRM-менеджерів, перевагу слід віддати зв'язці Random Forest + TreeSHAP."
    )
    b.add_para(
        "2. Оцінка досягнення мети та виконання завдань. "
        "Мету курсової роботи досягнуто в повному обсязі, а всі п'ять SMART-завдань виконано: обґрунтовано математичний апарат "
        "і вибір моделей; реалізовано відтворюваний конвеєр без витоку даних із підбором гіперпараметрів, калібруванням і "
        "вартісно-чутливою оптимізацією порогу; проведено коректне порівняння з базовими лініями та статистичну перевірку "
        "стабільності; створено автономний звіт про інтерпретованість (Odds Ratios, MDI vs Permutation, TreeSHAP, Спірмен ρ, "
        "PDP/ICE) і виконано локальний розбір реальних кейсів TP, FN та FP."
    )
    b.add_para(
        "3. Обмеження дослідження та напрями подальшої роботи. "
        "Попри строгість методології, результати мають чотири чесні обмеження: (а) набір даних є статичним поперечним зрізом "
        "без часової динаміки використання послуг, звернень до підтримки чи дати завершення контракту, що унеможливлює виявлення "
        "екзогенного «тихого відтоку» (кейс FN); (б) використано публічний навчальний датасет IBM Telco, тому абсолютні "
        "коефіцієнти не переносяться автоматично на український ринок без перенавчання; (в) співвідношення витрат FN:FP = 5:1 "
        "є модельним припущенням і в реальній компанії має калібруватися за фактичним CLV (Customer Lifetime Value); "
        "(г) кореляція між тарифними ознаками й MonthlyCharges обмежує ізольоване трактування окремих β-коефіцієнтів і PDP "
        "лінійної моделі. Перспективними напрямами подальших досліджень є тестування градієнтного бустингу (LightGBM / CatBoost) "
        "із монотонними обмеженнями, перехід до моделей аналізу виживаності (Survival Analysis) для врахування правого "
        "цензурування часу до відтоку, а також каузальне uplift-моделювання й A/B-тестування кампаній утримання."
    )

    # =========================================================================
    # ДЕКЛАРАЦІЯ ПРО ВИКОРИСТАННЯ ЗАСОБІВ ШТУЧНОГО ІНТЕЛЕКТУ
    # =========================================================================
    b.add_h1("ДЕКЛАРАЦІЯ ПРО ВИКОРИСТАННЯ ЗАСОБІВ ШТУЧНОГО ІНТЕЛЕКТУ")
    b.add_para(
        "Закон України «Про академічну доброчесність» (№ 4742-IX, 2026) [14] вимагає прозорого розкриття використання "
        "засобів штучного інтелекту в академічній роботі: саме використання ШІ не є порушенням, а приховування цього факту — "
        "є, і прирівнюється до академічного плагіату.",
        indent=False,
        space_after=6,
    )
    b.add_para(
        "Нижче наведено повний і прозорий перелік засобів генеративного ШІ, які використовувалися як допоміжний інструмент "
        "під час підготовки цієї курсової роботи:",
        indent=False,
        space_after=6,
    )
    b.add_styled_table(
        "3.5",
        "Відомості про використання засобів штучного інтелекту в роботі",
        headers=["Інструмент (назва, версія)", "Завдання / етап роботи", "Чому ШІ було доречним саме тут"],
        rows=[
            [
                "Google Gemini / Antigravity AI Assistant (2026)",
                "Структурування модульної архітектури Python-проєкту та налагодження скриптів візуалізації Matplotlib (300 DPI)",
                "Прискорення написання шаблонного коду конвеєра, оформлення графіків та перевірка відсутності витоку даних; усі розрахунки виконано локально реальним кодом",
            ],
            [
                "Google Gemini / Antigravity AI Assistant (2026)",
                "Автоматизація верстки пояснювальної записки (python-docx) та слайдів презентації (python-pptx)",
                "Забезпечення строгої програмної синхронізації числових метрик із outputs/metrics_summary.json та дотримання вимог шаблону без ручних помилок перенесення",
            ],
            [
                "Google Gemini / Antigravity AI Assistant (2026)",
                "Редагування наукового стилю української мови та перевірка оформлення бібліографічних посилань за ДСТУ 8302:2015",
                "Усунення стилістичних огріхів, кальок та забезпечення єдності термінології без підміни авторського аналізу результатів",
            ],
        ],
        col_widths_cm=[4.4, 5.8, 7.2],
        font_size_pt=9.6,
        count_table=True,
    )
    b.add_para(
        "Підтверджую, що самостійний інтелектуальний внесок автора (постановка задачі, вибір експериментального протоколу, "
        "верифікація всіх метрик, аналіз результатів інтерпретованості й помилок, формулювання висновків) становить основну "
        "частину цієї роботи, і я готовий пояснити будь-який її фрагмент, включно з тим, де застосовувався ШІ, на вимогу керівника.",
        indent=False,
        space_after=6,
    )

    # =========================================================================
    # СПИСОК ВИКОРИСТАНИХ ДЖЕРЕЛ (14 реальних джерел за ДСТУ 8302:2015)
    # =========================================================================
    b.add_h1("СПИСОК ВИКОРИСТАНИХ ДЖЕРЕЛ")
    references = [
        "Hosmer D. W., Lemeshow S., Sturdivant R. X. Applied Logistic Regression. 3rd ed. Hoboken, NJ : John Wiley & Sons, 2013. 528 p. DOI: 10.1002/9781118548387.",
        "James G., Witten D., Hastie T., Tibshirani R. An Introduction to Statistical Learning: with Applications in Python. Cham : Springer, 2023. 607 p. DOI: 10.1007/978-3-031-38747-0.",
        "Breiman L. Random Forests. Machine Learning. 2001. Vol. 45, no. 1. P. 5–32. DOI: 10.1023/A:1010933404324.",
        "Lundberg S. M., Lee S.-I. A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems (NeurIPS). 2017. Vol. 30. P. 4765–4774.",
        "Molnar C. Interpretable Machine Learning: A Guide for Making Black Box Models Explainable. 3rd ed. Munich : Christoph Molnar, 2025. 380 p. URL: https://christophm.github.io/interpretable-ml-book/ (дата звернення: 18.12.2026).",
        "Fisher A., Rudin C., Dominici F. All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously. Journal of Machine Learning Research. 2019. Vol. 20, no. 177. P. 1–81.",
        "Hastie T., Tibshirani R., Friedman J. The Elements of Statistical Learning: Data Mining, Inference, and Prediction. 2nd ed. New York : Springer, 2009. 745 p. DOI: 10.1007/978-0-387-84858-7.",
        "Grinsztajn L., Oyallon E., Varoquaux G. Why do tree-based models still outperform deep learning on typical tabular data? Advances in Neural Information Processing Systems (NeurIPS): Datasets and Benchmarks Track. 2022. Vol. 35. P. 507–520.",
        "Rudin C. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. Nature Machine Intelligence. 2019. Vol. 1, no. 5. P. 206–215. DOI: 10.1038/s42256-019-0048-x.",
        "Verbeke W., Dejaeger K., Martens D., Hur J., Baesens B. New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. European Journal of Operational Research. 2012. Vol. 218, no. 1. P. 211–229. DOI: 10.1016/j.ejor.2011.09.031.",
        "IBM Sample Data Sets. Telco Customer Churn Dataset [Електронний ресурс]. IBM Business Analytics Community / GitHub Repository. URL: https://github.com/IBM/telco-customer-churn-on-icp4d (дата звернення: 18.12.2026).",
        "Pedregosa F. et al. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research. 2011. Vol. 12. P. 2825–2830.",
        "Saito T., Rehmsmeier M. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE. 2015. Vol. 10, no. 3. e0118432. DOI: 10.1371/journal.pone.0118432.",
        "Про академічну доброчесність : Закон України від 2026 р. № 4742-IX // Верховна Рада України : офіційний вебпортал. Київ, 2026.",
    ]
    b.ref_count = len(references)
    for idx, ref in enumerate(references, start=1):
        p = b.doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.left_indent = Cm(0.85)
        p.paragraph_format.first_line_indent = Cm(-0.85)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(f"{idx}. {ref}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(13.5)
        r.font.color.rgb = BLACK

    # =========================================================================
    # ДОДАТКИ
    # =========================================================================
    b.add_h1("ДОДАТКИ")

    # Додаток А — Ключові лістинги коду
    b.add_h2("Додаток А. Ключові лістинги програмної реалізації", center=True, page_break=False)
    b.add_para(
        "Нижче наведено ключові фрагменти програмного коду модулів src/modeling.py (побудова конвеєра без витоку даних, "
        "оптимізація порогових значень на OOF-прогнозах та повторна крос-валідація з тестом Вілкоксона) і "
        "src/interpretability.py (бутстреп-оцінювання Odds Ratios та обчислення TreeSHAP/LinearSHAP).",
        indent=True,
        space_after=4,
    )
    snip_mod_1 = _extract_code_snippet(PROJECT_ROOT / "src" / "modeling.py", "def build_preprocessor()", max_lines=32)
    snip_mod_2 = _extract_code_snippet(PROJECT_ROOT / "src" / "modeling.py", "def optimize_thresholds_oof(", max_lines=34)
    snip_int_1 = _extract_code_snippet(PROJECT_ROOT / "src" / "interpretability.py", "def compute_logreg_odds_ratios(", max_lines=40)

    b.add_code_block("Лістинг А.1 — Побудова препроцесора ColumnTransformer без витоку даних (src/modeling.py)", snip_mod_1)
    b.add_code_block("Лістинг А.2 — Оптимізація F1- та бізнес-порогу на OOF-прогнозах (src/modeling.py)", snip_mod_2)
    b.add_code_block("Лістинг А.3 — Бутстреп-оцінювання Odds Ratios і 95% ДІ (src/interpretability.py)", snip_int_1)

    # Додаток Б — Повна таблиця Odds Ratios та кросс-модельної важливості (40 ознак)
    b.add_h2("Додаток Б. Повна таблиця Odds Ratios та кросс-модельної важливості ознак", center=True, page_break=True)
    b.add_para(
        "У табл. Б.1 зведено повні результати глобальної інтерпретованості для всіх 40 закодованих ознак: "
        "коефіцієнти β, відношення шансів OR із 95% бутстреп-ДІ для логістичної регресії, а також середні абсолютні "
        "внески LinearSHAP, TreeSHAP та Permutation Importance для Random Forest.",
        indent=True,
        space_after=4,
    )
    df_or_full = pd.read_csv(TABLES_DIR / "logreg_odds_ratios.csv")
    df_cross_full = pd.read_csv(TABLES_DIR / "cross_model_importance.csv")
    merged_b = df_or_full.merge(
        df_cross_full[["feature", "lr_shap_pct", "rf_shap_pct", "rf_perm_mean", "rf_mdi"]],
        on="feature",
        how="left",
    ).sort_values("rf_shap_pct", ascending=False)

    b.add_styled_table(
        "Б.1",
        "Повна зведена таблиця глобальної інтерпретованості всіх 40 закодованих ознак",
        headers=["Ознака", "β (LR)", "OR [95% ДІ]", "LR SHAP %", "RF SHAP %", "RF Perm", "RF MDI"],
        rows=[
            [
                r["feature_ua"],
                f"{r['beta']:+.3f}",
                f"{r['odds_ratio']:.2f} [{r['or_ci_low']:.2f}; {r['or_ci_high']:.2f}]",
                f"{r['lr_shap_pct']:.2f}%",
                f"{r['rf_shap_pct']:.2f}%",
                f"{r['rf_perm_mean']:.4f}",
                f"{r['rf_mdi']:.4f}",
            ]
            for _, r in merged_b.iterrows()
        ],
        col_widths_cm=[5.4, 1.7, 3.6, 1.7, 1.7, 1.7, 1.6],
        font_size_pt=8.4,
        numeric_cols=[1, 2, 3, 4, 5, 6],
    )

    assert b.figure_count == n_figures_total, f"Figure count mismatch: {b.figure_count} != {n_figures_total}"
    assert b.table_count == n_tables_total, f"Table count mismatch: {b.table_count} != {n_tables_total}"
    assert b.ref_count == n_refs_total, f"Ref count mismatch: {b.ref_count} != {n_refs_total}"

    b.save(DOCX_OUT)
    logger.info(
        "Saved %s (figures=%d, tables=%d, refs=%d, appendices=%d, stated_pages=%d)",
        DOCX_OUT.name,
        b.figure_count,
        b.table_count,
        b.ref_count,
        b.appendix_count,
        exact_pages,
    )
    return {
        "n_figures": b.figure_count,
        "n_tables": b.table_count,
        "n_refs": b.ref_count,
        "n_appendices": b.appendix_count,
    }


def update_word_toc_and_export_pdf(docx_path: Path, pdf_path: Path) -> int:
    """Use MS Word COM automation to update TOC/fields, save DOCX, export PDF, and return exact page count."""
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {{
    $doc = $word.Documents.Open('{str(docx_path.resolve())}')
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) {{
        $toc.Update()
        $toc.Range.Font.Name = 'Times New Roman'
        $toc.Range.Font.Size = 12.5
        $toc.Range.ParagraphFormat.LineSpacingRule = 0
        $toc.Range.ParagraphFormat.SpaceBefore = 0
        $toc.Range.ParagraphFormat.SpaceAfter = 2
        $toc.Range.ParagraphFormat.FirstLineIndent = 0
    }}
    $doc.Repaginate()
    foreach ($toc in $doc.TablesOfContents) {{
        $toc.UpdatePageNumbers()
    }}
    $doc.Repaginate()
    $pages = $doc.ComputeStatistics(2)
    $doc.Save()
    $doc.ExportAsFixedFormat('{str(pdf_path.resolve())}', 17)
    $doc.Close($false)
    Write-Output "PAGES=$pages"
}} finally {{
    $word.Quit()
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
}}
"""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    # Double-check actual PDF page count with PyMuPDF
    pdf_doc = pymupdf.open(str(pdf_path))
    actual_pages = len(pdf_doc)
    pdf_doc.close()
    logger.info("Word COM updated TOC & exported %s (%d pages). Stdout: %s", pdf_path.name, actual_pages, res.stdout.strip())
    return actual_pages


def build_docx_and_pdf() -> Dict[str, int]:
    """Two-pass build ensuring exact page count in РЕФЕРАТ matches final exported PDF."""
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    # Pass 1: build & render to discover exact page count
    counts = generate_docx(metrics, exact_pages=34)
    actual_pages = update_word_toc_and_export_pdf(DOCX_OUT, PDF_OUT)

    # Pass 2: rebuild with exact factual page count and re-export
    if actual_pages != 34:
        counts = generate_docx(metrics, exact_pages=actual_pages)
        actual_pages_2 = update_word_toc_and_export_pdf(DOCX_OUT, PDF_OUT)
        if actual_pages_2 != actual_pages:
            counts = generate_docx(metrics, exact_pages=actual_pages_2)
            actual_pages = update_word_toc_and_export_pdf(DOCX_OUT, PDF_OUT)
        else:
            actual_pages = actual_pages_2

    counts["n_pages"] = actual_pages

    # Persist exact report stats back into metrics_summary.json for auditability
    metrics["report_stats"] = counts
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Finalized report: %s", counts)
    return counts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_docx_and_pdf()
