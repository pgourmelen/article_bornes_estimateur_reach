"""Consistent publication styling aligned with the article (Noto Sans, 11pt)."""

from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")

# Colorblind-safe Okabe-Ito inspired scientific palette
PALETTE = {
    "blue": "#005A9C",
    "orange": "#D95F02",
    "green": "#1B9E77",
    "purple": "#7570B3",
    "red": "#B2182B",
    "slate": "#4D4D4D",
    "light_blue": "#A6CEE3",
    "light_orange": "#FDBF6F",
    "light_gray": "#D9D9D9",
}


def apply_paper_style() -> None:
    """Configure Matplotlib rcParams for crisp vector PDF figures."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans", "DejaVu Sans", "Liberation Sans", "Arial"],
            "mathtext.fontset": "stixsans",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.6,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
