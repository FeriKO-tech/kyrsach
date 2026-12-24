"""
Unified plotting style, color palette, and figure saving helpers (300 DPI).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

PALETTE = {
    "logreg": "#1B365D",       # Dark Navy Blue — Logistic Regression
    "rf": "#2E8B57",           # Emerald Green — Random Forest
    "risk": "#C0392B",         # Muted Crimson — Churn / Risk / Errors
    "baseline": "#7F8C8D",     # Slate Gray — Trivial Baseline
    "baseline_alt": "#95A5A6", # Lighter Gray — Second Baseline
    "accent": "#2C5F8A",       # Steel Blue — Secondary Accent
    "gold": "#D4AC0D",         # Warm Ochre — Threshold / Highlight
    "retained": "#1B365D",     # Retained class
    "churn": "#C0392B",        # Churn class
    "bg_light": "#F8FAFC",
    "grid": "#DCE3EA",
    "text": "#1F2933",
}


def apply_plot_style() -> None:
    """Apply clean publication-grade matplotlib settings with full Ukrainian Cyrillic support."""
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
            "axes.edgecolor": "#B0BEC5",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.75,
            "axes.axisbelow": True,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": PALETTE["text"],
            "axes.labelsize": 10,
            "axes.labelcolor": PALETTE["text"],
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": PALETTE["text"],
            "ytick.color": PALETTE["text"],
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CFD8DC",
            "legend.framealpha": 0.94,
            "text.color": PALETTE["text"],
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Save figure at 300 DPI with tight bounding box and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
