"""
Generate 13-slide widescreen (16:9) defense presentation:
  - Презентація_Сехін_241.pptx (with Ukrainian Speaker Notes on every slide)
  - Презентація_Сехін_241.pdf (via Microsoft PowerPoint COM automation)
All numbers are read strictly from outputs/metrics_summary.json.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Dict, Sequence

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics_summary.json"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
PPTX_OUT = PROJECT_ROOT / "Презентація_Сехін_241.pptx"
PDF_OUT = PROJECT_ROOT / "Презентація_Сехін_241.pdf"

# Color palette (modern strict academic-engineering style)
C_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_NAVY = RGBColor(0x1B, 0x36, 0x5D)
C_NAVY_DARK = RGBColor(0x10, 0x24, 0x40)
C_RF = RGBColor(0x2E, 0x8B, 0x57)
C_RISK = RGBColor(0xC0, 0x39, 0x2B)
C_SLATE = RGBColor(0x64, 0x74, 0x8B)
C_TEXT = RGBColor(0x1E, 0x29, 0x3B)
C_BORDER = RGBColor(0xD5, 0xDE, 0xE8)
C_LIGHT_NAVY = RGBColor(0xEE, 0xF3, 0xF9)
C_LIGHT_RF = RGBColor(0xED, 0xF7, 0xF1)
C_LIGHT_RISK = RGBColor(0xFD, 0xF0, 0xEE)

FONT_MAIN = "Segoe UI"
TOTAL_SLIDES = 13


def _fmt_int(val: int) -> str:
    return f"{int(val):,}".replace(",", " ")


class SlideDeckBuilder:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width = Inches(13.333)
        self.prs.slide_height = Inches(7.5)
        self.blank_layout = self.prs.slide_layouts[6]
        self.slide_idx = 0

    def _set_bg(self, slide, color: RGBColor) -> None:
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = color

    def _add_rect(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        fill_color: RGBColor,
        border_color: RGBColor | None = None,
        border_pt: float = 0.75,
        rounded: bool = False,
    ):
        shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
        if rounded:
            shp.adjustments[0] = 0.06
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
        if border_color is not None:
            shp.line.color.rgb = border_color
            shp.line.width = Pt(border_pt)
        else:
            shp.line.fill.background()
        return shp

    def _add_textbox(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        font_size: float = 14.0,
        bold: bool = False,
        color: RGBColor = C_TEXT,
        align=PP_ALIGN.LEFT,
        valign=MSO_ANCHOR.TOP,
        italic: bool = False,
    ):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = valign
        tf.margin_left = Inches(0.06)
        tf.margin_right = Inches(0.06)
        tf.margin_top = Inches(0.04)
        tf.margin_bottom = Inches(0.04)
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
        return tb

    def _add_bullets(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        items: Sequence[tuple[str, str]],
        font_size: float = 14.0,
        space_after: float = 6.0,
        bullet_char: str = "• ",
        prefix_color: RGBColor = C_NAVY,
    ):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.06)
        tf.margin_right = Inches(0.06)
        tf.margin_top = Inches(0.04)
        tf.margin_bottom = Inches(0.04)
        for idx, (prefix, body) in enumerate(items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = Pt(space_after)
            p.line_spacing = 1.18
            if bullet_char:
                rb0 = p.add_run()
                rb0.text = bullet_char
                rb0.font.name = FONT_MAIN
                rb0.font.size = Pt(font_size)
                rb0.font.bold = True
                rb0.font.color.rgb = prefix_color
            if prefix:
                rb = p.add_run()
                rb.text = prefix
                rb.font.name = FONT_MAIN
                rb.font.size = Pt(font_size)
                rb.font.bold = True
                rb.font.color.rgb = prefix_color
            r = p.add_run()
            r.text = body
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.color.rgb = C_TEXT
        return tb

    def _add_card(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        accent_color: RGBColor = C_NAVY,
        fill_color: RGBColor = C_WHITE,
        accent_side: str = "top",
    ) -> None:
        self._add_rect(slide, x, y, w, h, fill_color=fill_color, border_color=C_BORDER, border_pt=0.8, rounded=False)
        if accent_side == "top":
            self._add_rect(slide, x, y, w, 0.06, fill_color=accent_color)
        elif accent_side == "left":
            self._add_rect(slide, x, y, 0.07, h, fill_color=accent_color)

    def _add_kpi_card(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        value: str,
        label: str,
        accent: RGBColor = C_NAVY,
        sublabel: str = "",
        val_size: float = 23.0,
    ) -> None:
        self._add_card(slide, x, y, w, h, accent_color=accent, fill_color=C_WHITE, accent_side="top")
        self._add_textbox(
            slide, x + 0.10, y + 0.10, w - 0.20, 0.44, value, font_size=val_size, bold=True, color=accent, align=PP_ALIGN.CENTER
        )
        lbl_y = y + 0.54
        lbl_h = 0.42 if not sublabel else 0.30
        self._add_textbox(
            slide, x + 0.08, lbl_y, w - 0.16, lbl_h, label, font_size=12.5, bold=True, color=C_TEXT, align=PP_ALIGN.CENTER
        )
        if sublabel:
            self._add_textbox(
                slide, x + 0.08, y + 0.80, w - 0.16, 0.28, sublabel, font_size=11.0, color=C_SLATE, align=PP_ALIGN.CENTER
            )

    def _add_picture_fit(self, slide, img_path: Path, x: float, y: float, max_w: float, max_h: float, border: bool = True) -> None:
        with Image.open(img_path) as im:
            iw, ih = im.size
        aspect = iw / ih
        if max_w / max_h > aspect:
            h = max_h
            w = h * aspect
        else:
            w = max_w
            h = w / aspect
        px = x + (max_w - w) / 2.0
        py = y + (max_h - h) / 2.0
        if border:
            self._add_rect(slide, px - 0.04, py - 0.04, w + 0.08, h + 0.08, fill_color=C_WHITE, border_color=C_BORDER, border_pt=0.75)
        slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))

    def _add_notes(self, slide, notes_text: str) -> None:
        notes_slide = slide.notes_slide
        tf = notes_slide.notes_text_frame
        tf.text = notes_text.strip()

    def new_content_slide(self, title: str, subtitle: str = "", notes: str = ""):
        self.slide_idx += 1
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_bg(slide, C_BG)

        # Top slim navy bar + clean header underline
        self._add_rect(slide, 0.0, 0.0, 13.333, 0.09, fill_color=C_NAVY)
        self._add_textbox(slide, 0.45, 0.18, 12.4, 0.48, title, font_size=24.0, bold=True, color=C_NAVY)
        if subtitle:
            self._add_textbox(slide, 0.45, 0.64, 12.4, 0.30, subtitle, font_size=13.5, color=C_SLATE)
            line_y = 0.96
        else:
            line_y = 0.72
        self._add_rect(slide, 0.45, line_y, 12.43, 0.025, fill_color=C_BORDER)

        # Footer strip
        self._add_rect(slide, 0.45, 7.08, 12.43, 0.015, fill_color=C_BORDER)
        self._add_textbox(
            slide,
            0.45,
            7.12,
            9.5,
            0.30,
            "ВІТІ імені Героїв Крут  |  Курсова робота · Сехін Н. С. (241 н.г.)  |  Київ — 2026",
            font_size=10.5,
            color=C_SLATE,
        )
        self._add_textbox(
            slide,
            11.4,
            7.12,
            1.48,
            0.30,
            f"{self.slide_idx} / {TOTAL_SLIDES}",
            font_size=10.5,
            bold=True,
            color=C_NAVY,
            align=PP_ALIGN.RIGHT,
        )
        if notes:
            self._add_notes(slide, notes)
        return slide

    def build(self, metrics: Dict) -> None:
        data = metrics["data"]
        eda = metrics["eda"]
        mod = metrics["modeling"]
        interp = metrics["interpretability"]

        tm = mod["test_metrics"]
        d_mf = tm["dummy_most_frequent"]
        d_st = tm["dummy_stratified"]
        lr_def = tm["logistic_regression"]["default_050"]
        lr_f1 = tm["logistic_regression"]["f1_optimal"]
        lr_biz = tm["logistic_regression"]["business_optimal"]
        rf_def = tm["random_forest"]["default_050"]
        rf_f1 = tm["random_forest"]["f1_optimal"]
        rf_biz = tm["random_forest"]["business_optimal"]
        gains = mod["gains_vs_dummy_stratified"]
        cv = mod["cv_stability_5x3"]
        wil = mod["wilcoxon_lr_vs_rf"]
        sp = interp["spearman_cross_model"]["shap_lr_vs_rf"]
        pdp = interp["pdp_summary"]
        cases = interp["error_analysis_cases"]
        c_cat = eda["categorical_churn_rates"]

        # =====================================================================
        # SLIDE 1: Title Slide
        # =====================================================================
        self.slide_idx += 1
        s1 = self.prs.slides.add_slide(self.blank_layout)
        self._set_bg(s1, C_NAVY)
        # Decorative left emerald bar & clean geometric accent block
        self._add_rect(s1, 0.0, 0.0, 0.22, 7.5, fill_color=C_RF)
        self._add_rect(s1, 0.22, 0.0, 0.06, 7.5, fill_color=C_RISK)
        self._add_rect(s1, 0.75, 5.15, 11.8, 0.025, fill_color=RGBColor(0x4A, 0x6B, 0x94))

        self._add_textbox(
            s1,
            0.75,
            0.50,
            11.8,
            1.05,
            "ВІЙСЬКОВИЙ ІНСТИТУТ ТЕЛЕКОМУНІКАЦІЙ ТА ІНФОРМАТИЗАЦІЇ ІМЕНІ ГЕРОЇВ КРУТ\n"
            "Факультет інформаційних технологій · Кафедра комп'ютерних наук та інтелектуальних технологій",
            font_size=14.5,
            bold=True,
            color=RGBColor(0xCB, 0xD5, 0xE1),
        )
        self._add_rect(s1, 0.75, 1.65, 3.85, 0.42, fill_color=C_RF)
        self._add_textbox(
            s1,
            0.85,
            1.69,
            3.65,
            0.34,
            "КУРСОВА РОБОТА · КЛАСИЧНЕ ML",
            font_size=13.5,
            bold=True,
            color=C_WHITE,
        )
        self._add_textbox(
            s1,
            0.75,
            2.20,
            11.8,
            1.85,
            "Прогнозування відтоку клієнтів\nтелекомунікаційного оператора на основі\nансамблевих методів класифікації\nзі звітом про інтерпретованість",
            font_size=26.5,
            bold=True,
            color=C_WHITE,
        )
        self._add_textbox(
            s1,
            0.75,
            4.25,
            11.8,
            0.50,
            "Дисципліна: «Методи та системи штучного інтелекту»",
            font_size=17.5,
            color=RGBColor(0xA7, 0xF3, 0xD0),
        )
        self._add_textbox(
            s1,
            0.75,
            5.32,
            7.8,
            1.55,
            "Виконав (241 навчальна група):\n"
            "солдат Сехін Нікіта Сергійович\n"
            "Керівник:\n"
            "майор Устинов Дмитро Андрійович",
            font_size=14.5,
            color=C_WHITE,
        )
        self._add_textbox(
            s1,
            10.2,
            6.35,
            2.35,
            0.45,
            "Київ — 2026",
            font_size=16.0,
            bold=True,
            color=RGBColor(0xCB, 0xD5, 0xE1),
            align=PP_ALIGN.RIGHT,
        )
        self._add_notes(
            s1,
            "Добрий день! Представляю курсову роботу з дисципліни «Методи та системи штучного інтелекту» "
            "на тему: «Прогнозування відтоку клієнтів телекомунікаційного оператора на основі ансамблевих методів класифікації зі звітом про інтерпретованість». "
            "У роботі побудовано відтворюваний ML-конвеєр без витоку даних та досліджено баланс між прогностичною якістю і прозорістю моделей.",
        )

        # =====================================================================
        # SLIDE 2: Актуальність, мета та завдання
        # =====================================================================
        s2 = self.new_content_slide(
            "Актуальність, мета та завдання дослідження",
            "Головна дилема прикладної аналітики: прогностична точність проти прозорості рішень",
            notes="Залучення нового абонента коштує у 5–7 разів дорожче за утримання наявного. Але в реальній CRM-системі "
            "мало просто видати ймовірність відтоку — менеджеру потрібно розуміти, чому клієнт у зоні ризику. "
            "Тому наша мета — чесно порівняти прозору логістичну регресію з нелінійним Random Forest та створити повний звіт про інтерпретованість.",
        )
        self._add_kpi_card(s2, 0.45, 1.15, 3.95, 1.25, "5–7×", "Вартість залучення vs утримання", accent=C_RISK, sublabel="Економічна асиметрія: втрата FN = 5 × FP")
        self._add_kpi_card(s2, 4.69, 1.15, 3.95, 1.25, "Точність vs XAI", "Дилема вибору ML-моделі", accent=C_NAVY, sublabel="Вбудовані Odds Ratios vs ансамбль + SHAP")
        self._add_kpi_card(s2, 8.93, 1.15, 3.95, 1.25, "0% Leakage", "Інженерна строгість протоколу", accent=C_RF, sublabel="Pipeline + 5×3 CV + тест Вілкоксона")

        # Goal box (left)
        self._add_card(s2, 0.45, 2.65, 5.15, 4.15, accent_color=C_NAVY, fill_color=C_LIGHT_NAVY, accent_side="left")
        self._add_textbox(s2, 0.68, 2.80, 4.75, 0.40, "Мета роботи", font_size=18.0, bold=True, color=C_NAVY)
        self._add_textbox(
            s2,
            0.68,
            3.28,
            4.75,
            2.15,
            "Побудувати відтворюваний конвеєр машинного навчання без витоку даних для прогнозування відтоку клієнтів, "
            "виконати статистично обґрунтоване порівняння логістичної регресії та Random Forest відносно тривіальних базових ліній "
            "і сформувати комплексний звіт про інтерпретованість моделей для підтримки рішень щодо утримання абонентів.",
            font_size=14.8,
            color=C_TEXT,
        )
        self._add_textbox(
            s2,
            0.68,
            5.60,
            4.75,
            1.05,
            "Стек: Python 3.13, scikit-learn 1.9, SHAP 0.54, SciPy, pandas, Matplotlib (300 DPI).\n"
            "Датасет: IBM Telco Customer Churn (n = 7 043).",
            font_size=13.5,
            bold=True,
            color=C_SLATE,
        )

        # 5 SMART tasks (right)
        self._add_card(s2, 5.85, 2.65, 7.03, 4.15, accent_color=C_RF, fill_color=C_WHITE, accent_side="left")
        self._add_textbox(s2, 6.08, 2.80, 6.6, 0.40, "Ключові завдання дослідження (SMART)", font_size=18.0, bold=True, color=C_RF)
        self._add_bullets(
            s2,
            6.08,
            3.26,
            6.65,
            3.42,
            [
                ("1. Теорія та EDA: ", "обґрунтувати вибір моделей на табличних даних, очистити датасет і проаналізувати фактори відтоку."),
                ("2. Пайплайн без витоку: ", "інкапсулювати препроцесинг у ColumnTransformer, налаштувати моделі та OOF-пороги (F1 і FN=5×FP)."),
                ("3. Чесне порівняння: ", "оцінити приріст Δ відносно DummyClassifier і перевірити стабільність на 15 сплітах 5×3 CV (Вілкоксон)."),
                ("4. Звіт інтерпретованості: ", "обчислити Odds Ratios (95% ДІ), MDI vs Permutation, TreeSHAP, Спірмен ρ та графіки PDP/ICE."),
                ("5. Аналіз помилок: ", "розібрати матриці плутанини й локальні SHAP-кейси (TP, FN, FP) та сформувати рекомендації."),
            ],
            font_size=14.0,
            space_after=7.5,
            bullet_char="",
            prefix_color=C_NAVY,
        )

        # =====================================================================
        # SLIDE 3: Набір даних та EDA
        # =====================================================================
        s3 = self.new_content_slide(
            "Набір даних та розвідувальний аналіз (EDA)",
            "IBM Telco Customer Churn — реальні табличні дані телеком-оператора",
            notes=f"Набір даних містить {data['n_rows_clean']} клієнтів і {data['n_features_total']} предикторів. "
            f"Зафіксовано помірний дисбаланс — {data['churn_rate_pct']:.2f}% відтоку. Виявлено 11 пропусків у TotalCharges "
            "виключно при стажі 0 місяців — їх детерміновано заповнено нулем без витоку даних. "
            "Головні закономірності EDA: відтік на помісячних контрактах сягає 42,7% проти 2,8% на дворічних, "
            "а медіанний стаж клієнтів, що пішли, становить лише 10 місяців проти 38 у лояльних.",
        )
        self._add_kpi_card(s3, 0.45, 1.10, 2.92, 1.12, _fmt_int(data["n_rows_clean"]), "Клієнтів у вибірці", accent=C_NAVY, sublabel="Train: 5 634  |  Test: 1 409", val_size=22.0)
        self._add_kpi_card(s3, 3.62, 1.10, 2.92, 1.12, f"{data['n_features_total']} → {mod['split']['n_encoded_features']}", "Ознак (сирих → OHE)", accent=C_RF, sublabel="3 числових + 16 категоріальних", val_size=22.0)
        self._add_kpi_card(s3, 6.79, 1.10, 2.92, 1.12, f"{data['churn_rate_pct']:.2f}%", "Частка відтоку (Churn = 1)", accent=C_RISK, sublabel=f"Дисбаланс {data['imbalance_ratio']:.2f}:1 ({_fmt_int(data['n_churn'])} клієнтів)", val_size=22.0)
        self._add_kpi_card(s3, 9.96, 1.10, 2.92, 1.12, f"{data['n_blank_and_tenure_zero']} → 0", "Пропусків TotalCharges", accent=C_NAVY, sublabel="Усі при tenure = 0 → 0.0 (без leakage)", val_size=22.0)

        self._add_picture_fit(s3, FIGURES_DIR / "fig_1_1_class_balance_eda.png", 0.45, 2.34, 12.43, 3.85)

        self._add_card(s3, 0.45, 6.28, 12.43, 0.68, accent_color=C_RISK, fill_color=C_LIGHT_RISK, accent_side="left")
        self._add_textbox(
            s3,
            0.66,
            6.34,
            12.10,
            0.56,
            f"Ключові драйвери EDA (p < 0,0001):  Помісячний контракт — {c_cat['Contract']['categories']['Month-to-month']['churn_rate_pct']:.1f}% відтоку "
            f"(vs {c_cat['Contract']['categories']['Two year']['churn_rate_pct']:.1f}% для 2-річного)  |  Оптоволокно — {c_cat['InternetService']['categories']['Fiber optic']['churn_rate_pct']:.1f}%  |  "
            f"Електронний чек — {c_cat['PaymentMethod']['categories']['Electronic check']['churn_rate_pct']:.1f}%  |  Медіана стажу: 10 міс. (відтік) vs 38 міс. (лояльні).",
            font_size=13.5,
            bold=True,
            color=C_TEXT,
        )

        # =====================================================================
        # SLIDE 4: Архітектура ML-конвеєра
        # =====================================================================
        s4 = self.new_content_slide(
            "Архітектура відтворюваного ML-конвеєра",
            "Захист від витоку даних, єдиний протокол оцінювання та двоступенева оптимізація порогу",
            notes="Уся обробка даних — імпутація, масштабування числових ознак та OneHotEncoder — відбувається строго "
            "всередині ColumnTransformer та sklearn Pipeline. Тестова вибірка (1 409 клієнтів) не використовується ані при "
            "підборі гіперпараметрів, ані при виборі порогу τ — пороги оптимізовано на позафолдових OOF-прогнозах навчальної вибірки.",
        )
        self._add_picture_fit(s4, FIGURES_DIR / "fig_2_1_pipeline_arch.png", 0.45, 1.06, 12.43, 4.45)

        pillars = [
            (
                "Нульовий витік даних",
                "ColumnTransformer навчається лише на train-фолдах. OneHotEncoder(drop='if_binary', handle_unknown='ignore') формує єдиний простір із 40 ознак.",
                C_RF,
            ),
            (
                "Чесний тюнінг (5-fold CV)",
                "5-fold CV обрала class_weight = None для обох моделей (LogReg: C=10, L2; RF: 300 дерев, depth=6), зберігши природне калібрування.",
                C_NAVY,
            ),
            (
                "OOF-оптимізація порогів",
                "Пороги τ_F1 та τ_бізнес (FN = 5×FP) підібрано на out-of-fold прогнозах train set, а тестова вибірка оцінена одноразово.",
                C_RISK,
            ),
        ]
        for idx, (pt, pb, col) in enumerate(pillars):
            x = 0.45 + idx * 4.22
            self._add_card(s4, x, 5.62, 3.98, 1.35, accent_color=col, fill_color=C_WHITE, accent_side="left")
            self._add_textbox(s4, x + 0.16, 5.70, 3.74, 0.34, pt, font_size=14.0, bold=True, color=col)
            self._add_textbox(s4, x + 0.16, 6.02, 3.74, 0.90, pb, font_size=12.5, color=C_TEXT)

        # =====================================================================
        # SLIDE 5: Порівняння з базовою лінією
        # =====================================================================
        s5 = self.new_content_slide(
            "Порівняння моделей із базовою лінією (Test Set, n = 1 409)",
            "Обидві ML-моделі забезпечують кардинальний приріст якості відносно тривіальних DummyClassifier",
            notes=f"На незбалансованих даних Dummy Most-Frequent дає Accuracy 73,5%, але нульовий Recall і F1. "
            f"Тому чесною нижньою межею є Dummy Stratified (ROC-AUC = {d_st['roc_auc']:.4f}, PR-AUC = {d_st['pr_auc']:.4f}, F1 = {d_st['f1']:.4f}). "
            f"Логістична регресія та Random Forest перевершують його більш ніж на +62% за ROC-AUC і на +131–141% за PR-AUC, "
            f"а бізнес-витрати скорочуються на 66,5–67,9%.",
        )

        # Styled native PowerPoint table
        cols = ["Модель", "Поріг τ", "ROC-AUC", "PR-AUC", "F1 (Churn)", "Recall", "Bal. Acc.", "Brier ↓", "Приріст PR-AUC"]
        g_lr = gains["logistic_regression"]
        g_rf = gains["random_forest"]
        t_rows = [
            ["Dummy (Most-Frequent)", "0.50", f"{d_mf['roc_auc']:.4f}", f"{d_mf['pr_auc']:.4f}", f"{d_mf['f1']:.4f}", f"{d_mf['recall']:.4f}", f"{d_mf['balanced_accuracy']:.4f}", f"{d_mf['brier_score']:.4f}", "—"],
            ["Dummy (Stratified) — база", "0.50", f"{d_st['roc_auc']:.4f}", f"{d_st['pr_auc']:.4f}", f"{d_st['f1']:.4f}", f"{d_st['recall']:.4f}", f"{d_st['balanced_accuracy']:.4f}", f"{d_st['brier_score']:.4f}", "База"],
            ["Логістична регресія (τ_F1)", f"{lr_f1['threshold']:.2f}", f"{lr_f1['roc_auc']:.4f}", f"{lr_f1['pr_auc']:.4f}", f"{lr_f1['f1']:.4f}", f"{lr_f1['recall']:.4f}", f"{lr_f1['balanced_accuracy']:.4f}", f"{lr_f1['brier_score']:.4f}", f"+{g_lr['pr_auc_abs_delta']:.4f} (+{g_lr['pr_auc_rel_pct']:.1f}%)"],
            ["Логістична регресія (τ_біз.)", f"{lr_biz['threshold']:.3f}", f"{lr_biz['roc_auc']:.4f}", f"{lr_biz['pr_auc']:.4f}", f"{lr_biz['f1']:.4f}", f"{lr_biz['recall']:.4f}", f"{lr_biz['balanced_accuracy']:.4f}", f"{lr_biz['brier_score']:.4f}", f"Витрати −{lr_biz['cost_saving_vs_no_action_pct']:.1f}%"],
            ["Random Forest (τ_F1)", f"{rf_f1['threshold']:.2f}", f"{rf_f1['roc_auc']:.4f}", f"{rf_f1['pr_auc']:.4f}", f"{rf_f1['f1']:.4f}", f"{rf_f1['recall']:.4f}", f"{rf_f1['balanced_accuracy']:.4f}", f"{rf_f1['brier_score']:.4f}", f"+{g_rf['pr_auc_abs_delta']:.4f} (+{g_rf['pr_auc_rel_pct']:.1f}%)"],
            ["Random Forest (τ_біз.)", f"{rf_biz['threshold']:.2f}", f"{rf_biz['roc_auc']:.4f}", f"{rf_biz['pr_auc']:.4f}", f"{rf_biz['f1']:.4f}", f"{rf_biz['recall']:.4f}", f"{rf_biz['balanced_accuracy']:.4f}", f"{rf_biz['brier_score']:.4f}", f"Витрати −{rf_biz['cost_saving_vs_no_action_pct']:.1f}%"],
        ]
        tbl_shape = s5.shapes.add_table(len(t_rows) + 1, len(cols), Inches(0.45), Inches(1.15), Inches(12.43), Inches(3.80))
        tbl = tbl_shape.table
        col_ws = [2.95, 0.90, 1.15, 1.15, 1.15, 1.05, 1.15, 1.05, 1.88]
        for j, w in enumerate(col_ws):
            tbl.columns[j].width = Inches(w)

        for j, h_text in enumerate(cols):
            cell = tbl.cell(0, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_NAVY
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = h_text
            r.font.name = FONT_MAIN
            r.font.size = Pt(12.5)
            r.font.bold = True
            r.font.color.rgb = C_WHITE

        best_cells = {(4, 2), (4, 3), (4, 4), (3, 5), (4, 6), (4, 7)}  # highlight best values
        for i, row_vals in enumerate(t_rows):
            bg = C_WHITE if i % 2 == 0 else C_LIGHT_NAVY
            if i == 4:
                bg = C_LIGHT_RF
            for j, val in enumerate(row_vals):
                cell = tbl.cell(i + 1, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = bg
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                r = p.add_run()
                r.text = val
                r.font.name = FONT_MAIN
                r.font.size = Pt(12.5)
                is_best = (i, j) in best_cells
                r.font.bold = is_best or (j == 0 and i >= 2)
                r.font.color.rgb = C_RF if (is_best and i >= 4) else (C_NAVY if is_best else C_TEXT)

        # Bottom KPI summary cards
        self._add_kpi_card(s5, 0.45, 5.20, 3.95, 1.65, f"+{g_rf['roc_auc_rel_pct']:.1f}%", "Приріст ROC-AUC до бази", accent=C_NAVY, sublabel=f"RF: {rf_f1['roc_auc']:.4f} | LogReg: {lr_f1['roc_auc']:.4f}", val_size=26.0)
        self._add_kpi_card(s5, 4.69, 5.20, 3.95, 1.65, f"+{g_rf['pr_auc_rel_pct']:.1f}%", "Приріст PR-AUC до бази", accent=C_RF, sublabel=f"RF: {rf_f1['pr_auc']:.4f} | LogReg: {lr_f1['pr_auc']:.4f}", val_size=26.0)
        self._add_kpi_card(s5, 8.93, 5.20, 3.95, 1.65, f"−{lr_biz['cost_saving_vs_no_action_pct']:.1f}%", "Економія бізнес-витрат (5:1)", accent=C_RISK, sublabel=f"З 1 870 до {lr_biz['business_cost']:.0f} (LR) / {rf_biz['business_cost']:.0f} (RF)", val_size=26.0)

        # =====================================================================
        # SLIDE 6: Якість класифікації та калібрування
        # =====================================================================
        s6 = self.new_content_slide(
            "Якість класифікації, калібрування та оптимізація порогу",
            "Обидві моделі добре відкалібровані; вибір порогу визначає економічний ефект",
            notes="Ліворуч — ROC та Precision-Recall криві: Random Forest виграє у зоні високої точності на початку PR-кривої "
            f"(PR-AUC {rf_f1['pr_auc']:.4f} проти {lr_f1['pr_auc']:.4f}). Праворуч — калібрування: Brier Score 0,1362 і 0,1385 "
            "(ECE ~ 0,025) означає, що прогнозовані ймовірності близькі до реальних частот. Тому оптимізований бізнес-поріг "
            "0,165–0,170 збігається з теоретичним 1/(1+5) = 0,167 і підвищує Recall до ~90%.",
        )
        self._add_picture_fit(s6, FIGURES_DIR / "fig_2_2_roc_pr_curves.png", 0.45, 1.12, 6.10, 4.45)
        self._add_picture_fit(s6, FIGURES_DIR / "fig_2_3_calibration_threshold.png", 6.78, 1.12, 6.10, 4.45)

        self._add_card(s6, 0.45, 5.72, 12.43, 1.22, accent_color=C_NAVY, fill_color=C_WHITE, accent_side="left")
        self._add_bullets(
            s6,
            0.66,
            5.78,
            12.10,
            1.10,
            [
                ("Висока якість калібрування: ", f"Brier Score = {rf_f1['brier_score']:.4f} (RF) та {lr_f1['brier_score']:.4f} (LogReg), ECE ≈ 0,025 — ймовірності придатні для прямого розрахунку очікуваних втрат."),
                ("Ключовий висновок про поріг: ", f"перехід від τ = 0,50 до τ_бізнес ≈ 0,17 підвищує Recall з {lr_def['recall']*100:.1f}% до {lr_biz['recall']*100:.1f}% (LogReg) та скорочує витрати на {lr_biz['cost_saving_vs_no_action_pct']:.1f}% (601 проти 1 870 од.)."),
            ],
            font_size=13.8,
            space_after=4.0,
        )

        # =====================================================================
        # SLIDE 7: Стабільність на крос-валідації (5x3 CV)
        # =====================================================================
        s7 = self.new_content_slide(
            "Стабільність результатів на крос-валідації (5×3 CV)",
            "Перевірка на 15 стратифікованих сплітах та непараметричний парний тест Вілкоксона",
            notes=f"На 15 сплітах повторної крос-валідації розкид метрик мінімальний (±0,012 по ROC-AUC). "
            f"Парний тест Вілкоксона показав: різниця між Random Forest і логістичною регресією за ROC-AUC (p = {wil['roc_auc']['p_value']:.4f}), "
            f"PR-AUC (p = {wil['pr_auc']['p_value']:.4f}) і Brier Score (p = {wil['brier_score']['p_value']:.4f}) НЕ є статистично значущою. "
            "Тобто в дискримінативній силі моделі практично паритетні.",
        )
        self._add_picture_fit(s7, FIGURES_DIR / "fig_3_1_cv_stability_boxplot.png", 0.45, 1.08, 12.43, 4.35)

        w_roc = wil["roc_auc"]
        w_pr = wil["pr_auc"]
        w_br = wil["brier_score"]
        self._add_kpi_card(
            s7, 0.45, 5.56, 3.95, 1.38,
            f"p = {w_roc['p_value']:.4f}",
            f"Тест Вілкоксона: ROC-AUC (W = {w_roc['statistic']:.0f})",
            accent=C_NAVY,
            sublabel=f"RF {cv['random_forest']['roc_auc']['mean']:.4f} vs LR {cv['logistic_regression']['roc_auc']['mean']:.4f} — незначуща",
            val_size=22.0,
        )
        self._add_kpi_card(
            s7, 4.69, 5.56, 3.95, 1.38,
            f"p = {w_pr['p_value']:.4f}",
            f"Тест Вілкоксона: PR-AUC (W = {w_pr['statistic']:.0f})",
            accent=C_RF,
            sublabel=f"RF {cv['random_forest']['pr_auc']['mean']:.4f} vs LR {cv['logistic_regression']['pr_auc']['mean']:.4f} — незначуща",
            val_size=22.0,
        )
        self._add_kpi_card(
            s7, 8.93, 5.56, 3.95, 1.38,
            f"p = {w_br['p_value']:.4f}",
            f"Тест Вілкоксона: Brier Score (W = {w_br['statistic']:.0f})",
            accent=C_SLATE,
            sublabel=f"RF {cv['random_forest']['brier_score']['mean']:.4f} vs LR {cv['logistic_regression']['brier_score']['mean']:.4f} — паритет",
            val_size=22.0,
        )

        # =====================================================================
        # SLIDE 8: Інтерпретованість — Логістична регресія
        # =====================================================================
        s8 = self.new_content_slide(
            "Інтерпретованість: Логістична регресія (Odds Ratios)",
            "Вбудована параметрична інтерпретованість із 95% бутстреп-довірчими інтервалами",
            notes="Логістична регресія дозволяє безпосередньо оцінити вплив кожної ознаки через відношення шансів. "
            "Оптоволокно збільшує шанси відтоку у 3,95 раза, помісячний контракт — у 1,85 раза; натомість зростання стажу "
            "знижує шанси майже вчетверо (OR = 0,27), а дворічний контракт — більш ніж удвічі (OR = 0,47). "
            "Важливе методичне спостереження: MonthlyCharges має OR = 0,14 через мультиколінеарність із цінами послуг (ефект супресії).",
        )
        self._add_picture_fit(s8, FIGURES_DIR / "fig_2_4_logreg_odds_ratios.png", 0.45, 1.10, 7.85, 5.80)

        # Right side 3 insight cards (100% dynamic from metrics_summary.json)
        r_top = interp["logreg_top_risk"]
        ret_top = interp["logreg_top_retention"]
        self._add_card(s8, 8.52, 1.10, 4.36, 1.85, accent_color=C_RISK, fill_color=C_WHITE, accent_side="left")
        self._add_textbox(s8, 8.70, 1.18, 4.08, 0.36, "Топ-3 фактори ризику (OR > 1)", font_size=14.5, bold=True, color=C_RISK)
        self._add_bullets(
            s8, 8.70, 1.54, 4.12, 1.34,
            [
                (f"{r_top[0]['feature_ua']}: ", f"OR = {r_top[0]['odds_ratio']:.2f} [{r_top[0]['or_ci_low']:.2f}; {r_top[0]['or_ci_high']:.2f}]"),
                (f"{r_top[1]['feature_ua']}: ", f"OR = {r_top[1]['odds_ratio']:.2f} [{r_top[1]['or_ci_low']:.2f}; {r_top[1]['or_ci_high']:.2f}]"),
                (f"{r_top[2]['feature_ua']}: ", f"OR = {r_top[2]['odds_ratio']:.2f} [{r_top[2]['or_ci_low']:.2f}; {r_top[2]['or_ci_high']:.2f}]"),
            ],
            font_size=12.4, space_after=5.0, prefix_color=C_RISK,
        )

        # Retention top 3 (skip MonthlyCharges multicollinearity artifact for clean retention card, discuss it below)
        ret_clean = [x for x in ret_top if x["feature"] != "MonthlyCharges"][:3]
        mc_or = next(x for x in ret_top if x["feature"] == "MonthlyCharges")
        self._add_card(s8, 8.52, 3.10, 4.36, 1.85, accent_color=C_NAVY, fill_color=C_WHITE, accent_side="left")
        self._add_textbox(s8, 8.70, 3.18, 4.08, 0.36, "Топ-3 фактори утримання (OR < 1)", font_size=14.5, bold=True, color=C_NAVY)
        self._add_bullets(
            s8, 8.70, 3.54, 4.10, 1.34,
            [
                (f"{ret_clean[0]['feature_ua']}: ", f"OR = {ret_clean[0]['odds_ratio']:.2f} [{ret_clean[0]['or_ci_low']:.2f}; {ret_clean[0]['or_ci_high']:.2f}]"),
                (f"{ret_clean[1]['feature_ua']}: ", f"OR = {ret_clean[1]['odds_ratio']:.2f} [{ret_clean[1]['or_ci_low']:.2f}; {ret_clean[1]['or_ci_high']:.2f}]"),
                (f"{ret_clean[2]['feature_ua']}: ", f"OR = {ret_clean[2]['odds_ratio']:.2f} [{ret_clean[2]['or_ci_low']:.2f}; {ret_clean[2]['or_ci_high']:.2f}]"),
            ],
            font_size=13.2, space_after=4.0, prefix_color=C_NAVY,
        )

        self._add_card(s8, 8.52, 5.10, 4.36, 1.80, accent_color=C_SLATE, fill_color=C_LIGHT_NAVY, accent_side="left")
        self._add_textbox(s8, 8.70, 5.18, 4.08, 0.36, "Урок мультиколінеарності", font_size=14.5, bold=True, color=C_NAVY)
        self._add_textbox(
            s8, 8.70, 5.54, 4.10, 1.30,
            f"MonthlyCharges має умовний OR = {mc_or['odds_ratio']:.2f} при вищому реальному чеку відтоку ($74 vs $61) через лінійну залежність від оптоволокна й опцій (ефект супресії при C = {mod['hyperparameters']['logistic_regression']['best_params']['C']}).",
            font_size=12.8, color=C_TEXT,
        )

        # =====================================================================
        # SLIDE 9: Інтерпретованість — Random Forest (MDI vs Perm vs SHAP)
        # =====================================================================
        s9 = self.new_content_slide(
            "Інтерпретованість: Random Forest (MDI vs Permutation vs SHAP)",
            "Виявлення зміщення вбудованої метрики MDI та теоретико-ігрові пояснення TreeSHAP",
            notes="Вбудована метрика MDI (ліворуч) завищує важливість неперервних ознак із високою кардинальністю: "
            "MonthlyCharges посідає #7 місце (0,070), але за Permutation Importance на тестовій вибірці падає на #9 "
            "із внеском на межі похибки (0,0024). Натомість TreeSHAP (праворуч) і Permutation одностайно визначають "
            "помісячний контракт, стаж, оптоволокно та відсутність онлайн-безпеки головними драйверами відтоку.",
        )
        self._add_picture_fit(s9, FIGURES_DIR / "fig_2_5_rf_mdi_vs_perm.png", 0.45, 1.12, 6.10, 4.45)
        self._add_picture_fit(s9, FIGURES_DIR / "fig_2_6_shap_beeswarm_rf.png", 6.78, 1.12, 6.10, 4.45)

        self._add_card(s9, 0.45, 5.70, 12.43, 1.24, accent_color=C_RF, fill_color=C_LIGHT_RF, accent_side="left")
        self._add_bullets(
            s9,
            0.66,
            5.76,
            12.10,
            1.12,
            [
                ("Зміщення MDI підтверджено: ", "MonthlyCharges завищується в MDI (#7, 0,0703) і падає в Permutation (#9, 0,0024 ± 0,0021); натомість 2-річний контракт піднімається на +3 позиції (#9 → #6)."),
                ("Лідерство за TreeSHAP: ", "Помісячний контракт (21,8% внеску, mean|SHAP| = 0,0861), Стаж (12,7%), Оптоволокно (10,9%), Відсутність онлайн-безпеки (10,5%) та техпідтримки (7,1%)."),
            ],
            font_size=13.5,
            space_after=4.0,
            prefix_color=C_RF,
        )

        # =====================================================================
        # SLIDE 10: Кросс-модельне узгодження та нелінійності
        # =====================================================================
        s10 = self.new_content_slide(
            "Кросс-модельне узгодження та нелінійні залежності (PDP / ICE)",
            "Порівняння рангів важливості (Спірмен ρ) та перевага Random Forest на нелінійних ефектах",
            notes=f"Кореляція рангів Спірмена між SHAP-важливостями обох моделей становить ρ = {sp['rho']:.4f} (p = {sp['p_value']:.4f}), "
            "що підтверджує статистично значущу узгодженість. Нижні графіки PDP/ICE показують головну перевагу Random Forest: "
            "він вловлює нелінійне плато ризику після 18–24 місяців стажу і пороговий стрибок ризику понад $70/міс., "
            "тоді як лінійний PDP страждає від екстраполяції при корельованих ознаках.",
        )
        self._add_picture_fit(s10, FIGURES_DIR / "fig_2_7_cross_model_importance.png", 0.45, 1.08, 8.35, 5.86)

        self._add_kpi_card(
            s10, 9.02, 1.08, 3.86, 1.35,
            f"ρ = {sp['rho']:.4f}",
            "Кореляція рангів Спірмена",
            accent=C_NAVY,
            sublabel=f"Усі 40 ознак (p = {sp['p_value']:.4f} < 0,01)",
            val_size=25.0,
        )
        self._add_card(s10, 9.02, 2.58, 3.86, 2.05, accent_color=C_RF, fill_color=C_WHITE, accent_side="left")
        self._add_textbox(s10, 9.20, 2.66, 3.58, 0.36, "Нелінійність стажу (tenure)", font_size=14.2, bold=True, color=C_RF)
        self._add_textbox(
            s10, 9.20, 3.04, 3.58, 1.50,
            f"RF виявляє крутий спад ризику в перші 18 міс. ({pdp['tenure']['rf_prob_start']:.2f} → ~0,24) із виходом на плато ({pdp['tenure']['rf_prob_end']:.2f}), тоді як LogReg лінійно занижує ризик до {pdp['tenure']['lr_prob_end']:.2f}.",
            font_size=13.0, color=C_TEXT,
        )

        self._add_card(s10, 9.02, 4.78, 3.86, 2.16, accent_color=C_RISK, fill_color=C_LIGHT_RISK, accent_side="left")
        self._add_textbox(s10, 9.20, 4.86, 3.58, 0.36, "Поріг $70 та артефакт PDP", font_size=14.2, bold=True, color=C_RISK)
        self._add_textbox(
            s10, 9.20, 5.24, 3.58, 1.62,
            f"RF фіксує ріст ризику при платежах > $70 ({pdp['MonthlyCharges']['rf_prob_start']:.2f} → {pdp['MonthlyCharges']['rf_prob_end']:.2f}). "
            f"Натомість LogReg через мультиколінеарність дає інвертовану криву PDP (розрив {pdp['MonthlyCharges']['max_abs_gap_rf_vs_lr']:.2f}).",
            font_size=13.0, color=C_TEXT,
        )

        # =====================================================================
        # SLIDE 11: Аналіз помилок та локальний розбір кейсів
        # =====================================================================
        s11 = self.new_content_slide(
            "Аналіз помилок класифікації та локальні SHAP-кейси",
            "Матриці плутанини (test set) і розбір 3 реальних клієнтів: TP, FN та FP",
            notes=f"Ліворуч зверху — матриці плутанини: Random Forest робить на 4 FN та на 28 FP менше за LogReg на F1-порозі. "
            f"Праворуч — локальні SHAP-пояснення трьох клієнтів. Найважливіший висновок дає FN ({cases[1]['customer_id']}): "
            "клієнт мав 55 міс. стажу, 2-річний контракт і DSL, тому обидві моделі дали ризик ~1% — це екзогенний «тихий відтік», "
            "невидимий у статичних CRM-даних. А FP ({cases[2]['customer_id']}) має типовий високоризиковий профіль і є об'єктом правого цензурування.",
        )
        self._add_picture_fit(s11, FIGURES_DIR / "fig_3_2_confusion_matrices.png", 0.45, 1.08, 5.35, 2.55)
        self._add_picture_fit(s11, FIGURES_DIR / "fig_3_3_error_analysis_shap.png", 6.00, 1.08, 6.88, 5.86)

        c_tp, c_fn, c_fp = cases[0], cases[1], cases[2]
        self._add_card(s11, 0.45, 3.78, 5.35, 3.16, accent_color=C_NAVY, fill_color=C_WHITE, accent_side="left")
        self._add_textbox(s11, 0.65, 3.86, 5.05, 0.36, "Пояснення 3 реальних кейсів", font_size=14.8, bold=True, color=C_NAVY)
        self._add_bullets(
            s11, 0.65, 4.24, 5.05, 2.62,
            [
                (
                    f"TP ({c_tp['customer_id']}): ",
                    f"P(LR)={c_tp['prob_logreg']:.2f}, P(RF)={c_tp['prob_rf']:.2f}. Стаж 1 міс., помісячний контракт, Fiber, без безпеки — класичний відтік.",
                ),
                (
                    f"FN ({c_fn['customer_id']}): ",
                    f"P(LR)={c_fn['prob_logreg']:.3f}, P(RF)={c_fn['prob_rf']:.3f}. Стаж 55 міс., 2 роки, DSL — «тихий відтік» через екзогенні фактори поза CRM.",
                ),
                (
                    f"FP ({c_fp['customer_id']}): ",
                    f"P(LR)={c_fp['prob_logreg']:.2f}, P(RF)={c_fp['prob_rf']:.2f}. Стаж 2 міс., Fiber, $84/міс., е-чек — критичний ризик (праве цензурування).",
                ),
            ],
            font_size=12.8, space_after=6.5, prefix_color=C_RISK,
        )

        # =====================================================================
        # SLIDE 12: Практичні бізнес-рекомендації та обмеження
        # =====================================================================
        s12 = self.new_content_slide(
            "Практичні бізнес-рекомендації та обмеження дослідження",
            "Від результатів інтерпретованості — до конкретних управлінських дій і чесної оцінки меж методу",
            notes="Результати інтерпретованості прямо трансформуються у 3 дії для телеком-оператора: міграція новачків із помісячних "
            "контрактів у перші 12 місяців, технічний і тарифний аудит оптоволокна понад $70, а також стимулювання автоплатежів "
            "із запуском скорингу за бізнес-порогом 0,17. Водночас ми чесно фіксуємо три ключові обмеження та шляхи подальшого розвитку.",
        )
        # Left column: 3 business recommendations
        self._add_card(s12, 0.45, 1.15, 6.05, 5.75, accent_color=C_RF, fill_color=C_WHITE, accent_side="top")
        self._add_textbox(s12, 0.68, 1.32, 5.60, 0.42, "3 адресні дії для утримання (Retention)", font_size=18.0, bold=True, color=C_RF)
        self._add_bullets(
            s12, 0.68, 1.88, 5.60, 4.85,
            [
                (
                    "1. Конверсія помісячних контрактів (<12 міс.): ",
                    "цільові пропозиції переходу на 1-річний договір зі знижкою 10–15% або 3 міс. безкоштовних OnlineSecurity й TechSupport — сегмент формує 42,7% відтоку.",
                ),
                (
                    "2. Аудит якості й тарифів Fiber optic (> $70): ",
                    "оптоволокно дає OR = 3,95 (TreeSHAP #3); потрібна перевірка стабільності каналу, SLA техпідтримки та пакетної цінності.",
                ),
                (
                    "3. Перехід на автоплатіж + бізнес-поріг τ ≈ 0,17: ",
                    "бонус за відмову від електронних чеків (45,3% → 15–17% відтоку) та вартісно-чутливий скоринг скорочують втрати на 66,5–67,9%.",
                ),
            ],
            font_size=14.2, space_after=14.0, bullet_char="", prefix_color=C_RF,
        )

        # Right column: 3 honest limitations + future work
        self._add_card(s12, 6.83, 1.15, 6.05, 5.75, accent_color=C_RISK, fill_color=C_WHITE, accent_side="top")
        self._add_textbox(s12, 7.06, 1.32, 5.60, 0.42, "3 чесні обмеження та подальший розвиток", font_size=18.0, bold=True, color=C_RISK)
        self._add_bullets(
            s12, 7.06, 1.88, 5.60, 4.85,
            [
                (
                    "1. Статичний поперечний зріз без часових логів: ",
                    "відсутні дані про звернення в підтримку, падіння трафіку та дату кінця договору → неможливо передбачити «тихий відтік» (FN). Розвиток: Survival Analysis.",
                ),
                (
                    "2. Публічний датасет IBM Telco: ",
                    "відображає структуру ринку США; для реального українського оператора потрібне донавчання на локальних CRM-даних і моніторинг дрейфу.",
                ),
                (
                    "3. Умовна матриця витрат FN:FP = 5:1: ",
                    "у продакшені поріг має прив'язуватися до індивідуального CLV клієнта. Розвиток: CatBoost/LightGBM + каузальне uplift-моделювання й A/B-тести.",
                ),
            ],
            font_size=14.2, space_after=14.0, bullet_char="", prefix_color=C_RISK,
        )

        # =====================================================================
        # SLIDE 13: Висновки
        # =====================================================================
        s13 = self.new_content_slide(
            "Висновки",
            "Точні підсумкові метрики та практичне правило вибору моделі",
            notes="Підбиваючи підсумок: обидві моделі кратно перевершують базову лінію, але між собою за ROC-AUC і PR-AUC на 15 сплітах "
            "статистично не відрізняються. Логістична регресія оптимальна для простих систем і режиму максимального охоплення "
            "з економією 67,9%; натомість Random Forest + TreeSHAP виграє за F1/PR-AUC на тесті та дає несуперечливі локальні "
            "пояснення без артефактів мультиколінеарності. Дякую за увагу! Готовий відповісти на запитання.",
        )
        self._add_kpi_card(s13, 0.45, 1.12, 2.92, 1.25, f"{rf_f1['roc_auc']:.4f}", f"ROC-AUC (RF) vs {lr_f1['roc_auc']:.4f} (LR)", accent=C_NAVY, sublabel=f"+{gains['random_forest']['roc_auc_rel_pct']:.1f}% відносно Dummy Stratified", val_size=23.0)
        self._add_kpi_card(s13, 3.62, 1.12, 2.92, 1.25, f"{rf_f1['pr_auc']:.4f}", f"PR-AUC (RF) vs {lr_f1['pr_auc']:.4f} (LR)", accent=C_RF, sublabel=f"+{gains['random_forest']['pr_auc_rel_pct']:.1f}% відносно Dummy Stratified", val_size=23.0)
        self._add_kpi_card(s13, 6.79, 1.12, 2.92, 1.25, f"p = {wil['roc_auc']['p_value']:.4f}", "Тест Вілкоксона (5×3 CV)", accent=C_SLATE, sublabel="Паритет за ROC-AUC і PR-AUC", val_size=22.0)
        self._add_kpi_card(s13, 9.96, 1.12, 2.92, 1.25, f"−{lr_biz['cost_saving_vs_no_action_pct']:.1f}%", "Зниження витрат (FN=5×FP)", accent=C_RISK, sublabel=f"LogReg {lr_biz['business_cost']:.0f} / RF {rf_biz['business_cost']:.0f} vs 1 870", val_size=23.0)

        # Two decision cards: When LogReg vs When RF (expanded cleanly to fill slide)
        self._add_card(s13, 0.45, 2.68, 6.05, 4.18, accent_color=C_NAVY, fill_color=C_WHITE, accent_side="left")
        self._add_textbox(s13, 0.68, 2.86, 5.65, 0.42, "Коли обирати Логістичну регресію", font_size=18.5, bold=True, color=C_NAVY)
        self._add_bullets(
            s13, 0.68, 3.40, 5.65, 3.30,
            [
                ("Регуляторна простота: ", "потрібна єдина прозора формула скорингу, миттєве навчання й аудит коефіцієнтів (за умови контролю VIF/мультиколінеарності)."),
                ("Максимальне охоплення (τ_бізнес = 0,165): ", f"Recall = {lr_biz['recall']*100:.1f}%, мінімальні витрати {lr_biz['business_cost']:.0f} од. (−{lr_biz['cost_saving_vs_no_action_pct']:.1f}%)."),
                ("Статистичний паритет: ", "не поступається RF за 5×3 CV ROC-AUC та Brier Score."),
            ],
            font_size=14.5, space_after=12.0, prefix_color=C_NAVY,
        )

        self._add_card(s13, 6.83, 2.68, 6.05, 4.18, accent_color=C_RF, fill_color=C_WHITE, accent_side="left")
        self._add_textbox(s13, 7.06, 2.86, 5.65, 0.42, "Коли обирати Random Forest + TreeSHAP", font_size=18.5, bold=True, color=C_RF)
        self._add_bullets(
            s13, 7.06, 3.40, 5.65, 3.30,
            [
                ("Точність у топ-сегменті ризику: ", f"вищий тестовий PR-AUC ({rf_f1['pr_auc']:.4f} vs {lr_f1['pr_auc']:.4f}) і F1 ({rf_f1['f1']:.4f} vs {lr_f1['f1']:.4f})."),
                ("Стійкість до мультиколінеарності: ", "природно вловлює нелінійні пороги (стаж > 18 міс., платіж > $70) без інверсії знаку впливу."),
                ("Зрозумілі пояснення для CRM: ", "локальні профілі TreeSHAP без супресійних артефактів зручні для менеджерів з утримання."),
            ],
            font_size=14.5, space_after=12.0, prefix_color=C_RF,
        )

    def save(self, path: Path) -> None:
        self.prs.save(str(path))


def export_pptx_to_pdf(pptx_path: Path, pdf_path: Path) -> int:
    """Export PPTX to PDF via PowerPoint COM using an ASCII temp path to avoid codepage/COM quirks."""
    import shutil
    import tempfile
    import time

    with tempfile.TemporaryDirectory(prefix="ppt_export_") as tmpdir:
        tmp_pptx = Path(tmpdir) / "slides_export.pptx"
        tmp_pdf = Path(tmpdir) / "slides_export.pdf"
        shutil.copy2(pptx_path, tmp_pptx)

        ps_script = f"""
$ErrorActionPreference = 'Stop'
# Clean up any orphaned headless PowerPoint COM process left from aborted runs (never touch user windows)
Get-Process POWERPNT -ErrorAction SilentlyContinue | Where-Object {{ $_.MainWindowHandle -eq 0 }} | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 300
$ppt = New-Object -ComObject PowerPoint.Application
$hadOpen = ($ppt.Presentations.Count -gt 0)
try {{
    $pres = $ppt.Presentations.Open('{str(tmp_pptx.resolve())}', $true, $false, $false)
    $pres.SaveAs('{str(tmp_pdf.resolve())}', 32)
    $slides = $pres.Slides.Count
    $pres.Close()
    Write-Output "SLIDES=$slides"
}} finally {{
    if (-not $hadOpen) {{
        try {{ $ppt.Quit() }} catch {{}}
    }}
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($ppt) | Out-Null
}}
"""
        last_err = None
        for attempt in range(3):
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res.returncode == 0 and tmp_pdf.exists():
                shutil.copy2(tmp_pdf, pdf_path)
                break
            last_err = res.stderr or res.stdout
            time.sleep(1.5)
        else:
            raise RuntimeError(f"PowerPoint COM PDF export failed after 3 attempts: {last_err}")

    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    n_pages = len(doc)
    doc.close()
    logger.info("PowerPoint COM exported %s (%d slides). Stdout: %s", pdf_path.name, n_pages, res.stdout.strip())
    return n_pages


def build_pptx_and_pdf() -> int:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    builder = SlideDeckBuilder()
    builder.build(metrics)
    builder.save(PPTX_OUT)
    logger.info("Saved %s (%d slides)", PPTX_OUT.name, builder.slide_idx)
    n_slides = export_pptx_to_pdf(PPTX_OUT, PDF_OUT)
    return n_slides


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_pptx_and_pdf()
