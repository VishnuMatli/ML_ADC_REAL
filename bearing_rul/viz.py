"""Live visualization dashboard.

Every pipeline stage gets its own figure.  Figures are updated during
training/iterations and saved as PNG so you can see each intermediary process
in real time.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg") if os.environ.get("RENDER_OFFLINE") else None
import matplotlib.pyplot as plt
import numpy as np


class Viz:
    def __init__(self, out_dir: str | Path):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.fig = None
        self.axes = None
        self.stage_name = ""
        self.live = matplotlib.get_backend().lower() != "agg"
        plt.ion()

    # ------------------------------------------------------------------ stage
    def stage(self, name: str, rows: int, cols: int, figsize=None):
        """Begin a new stage figure; returns flattened axes array."""
        plt.close("all")
        self.stage_name = name
        if figsize is None:
            figsize = (4.2 * cols, 2.6 * rows)
        self.fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
        self.fig.suptitle(name, fontsize=12, fontweight="bold")
        self.axes = axes.ravel()
        return self.axes

    def line(self, ax, y, title, color="C0", lw=1.0, label=None, **kw):
        ax.clear()
        ax.plot(np.asarray(y, dtype=float), color=color, lw=lw, label=label, **kw)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.25)
        if label:
            ax.legend(fontsize=7, loc="best")

    def scatter(self, ax, x, y, c=None, title="", s=10, cmap="tab10", **kw):
        ax.clear()
        ax.scatter(x, y, c=c, s=s, cmap=cmap, **kw)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.25)

    def heat(self, ax, m, title, cmap="viridis"):
        ax.clear()
        im = ax.imshow(np.asarray(m, dtype=float), aspect="auto", cmap=cmap)
        ax.set_title(title, fontsize=9)
        self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    def bar(self, ax, x, heights, title, color="C0", **kw):
        ax.clear()
        ax.bar(x, heights, color=color, **kw)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.25)

    def draw(self, pause=0.001):
        self.fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        backend = matplotlib.get_backend()
        if self.live and backend.lower() != "agg":
            plt.pause(pause)

    def save(self, dpi=150):
        self.draw()
        path = self.out / f"{self.stage_name}.png"
        self.fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"  [viz] saved {path}")

    def close(self):
        plt.close(self.fig)


def multi_line(ax, series, title, xlabel="time", ylabel="value"):
    """Plot several named series on one axis."""
    ax.clear()
    for name, y, c in series:
        ax.plot(np.asarray(y, dtype=float), label=name, color=c, lw=1.0)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="best")
