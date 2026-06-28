#!/usr/bin/env python3
from __future__ import annotations

import matplotlib as mpl


def apply() -> None:
    mpl.rcParams.update({
        "figure.dpi": 180,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.labelsize": 11,
        "axes.labelpad": 6,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": False,
        "grid.color": "#b0b0b0",
        "grid.alpha": 0.35,
        "grid.linewidth": 0.6,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 9.5,
        "legend.frameon": False,
        "legend.handletextpad": 0.5,
        "lines.linewidth": 1.4,
    })
