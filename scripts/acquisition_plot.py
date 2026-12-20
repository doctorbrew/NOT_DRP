"""ALFOSC acquisition figures with a shared detector orientation."""

import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

if __package__:
    from .plot_style import savefig_light, set_plotparams
else:
    from plot_style import savefig_light, set_plotparams

RED, BLUE = "xkcd:red", "xkcd:dodger blue"


def safe(text):
    return re.sub(r"[^a-zA-Z0-9 .+/-]", "-", text)


def draw(results, day, stem):
    nr = len(results)
    fig, axes = plt.subplots(nr, 3, figsize=(17, 6.45 * nr + 1.6), squeeze=False)
    fig.subplots_adjust(
        left=0.065,
        right=0.985,
        wspace=0.10,
        bottom=1.35 / fig.get_figheight(),
        top=1 - 1.6 / fig.get_figheight(),
        hspace=0.38,
    )
    fig.suptitle(
        r"NOT / ALFOSC $\quad$ Acquisition and slit placement $\quad$ " + day,
        fontsize=25,
        y=1 - 0.06 / fig.get_figheight(),
    )
    for row, (stats, views, extent, offsets) in zip(axes, results):
        w = stats["width_as"]
        op, sl = safe(stats["open"]), safe(stats["slit"])
        titles = [
            r"Legacy Surveys DR10 $r$",
            f"Open  /  {op[:-5]}",
            f"Through slit  /  {sl[:-5]}",
        ]
        for k, (ax, a, title) in enumerate(zip(row, views, titles)):
            if a is None:
                ax.axis("off")
                message = (
                    "No Gaia registration" if not len(offsets) else "DR10 unavailable"
                )
                ax.text(
                    0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes
                )
                continue
            b = np.median(a)
            high = max(a.max() - b, 1.0e-12)
            v = np.arcsinh((a - b) / (0.14 * high))
            ax.imshow(
                v,
                origin="lower",
                extent=extent,
                cmap="gray_r",
                vmin=-0.55,
                vmax=np.arcsinh(1 / 0.14),
                interpolation="nearest",
            )
            for dy in [-w / 2, w / 2]:
                ax.axhline(dy, c=BLUE, lw=1.9, ls="--")
            if len(offsets) > 1:
                ax.plot(*offsets[1], "o", ms=24, mec=RED, mew=2.1, mfc="none")
            if len(offsets):
                ax.plot(*offsets[0], "+", ms=13, mew=2.3, color=RED)
            ax.set(xlim=(-6.4, 6.4), ylim=(-6.4, 6.4))
            ax.set_title(title, pad=9)
            set_plotparams(ax, xticks=(3, 1), yticks=(3, 1))
            if k == int(views[0] is None):
                ax.set_ylabel(r"Across slit (arcsec)")
            else:
                ax.tick_params(labelleft=False)
            if k == 1:
                ax.set_xlabel(r"Along slit (arcsec)")
        name = safe(stats["target"])
        if stats.get("alias"):
            name += " / " + safe(stats["alias"])
        caption = stats["status"]
        if len(offsets):
            label = "ZTF median" if len(offsets) > 1 else stats["position_source"]
            caption += rf" $\quad$ {label} $\Delta_\perp = {stats['cross_as']:+.2f}^{{\prime\prime}}$"
        head = rf"{name} $\qquad$ {w:.1f}$^{{\prime\prime}}$ slit $\qquad$ {caption}"
        fig.text(
            0.525,
            row[1].get_position().y1 + 0.55 / fig.get_figheight(),
            head,
            ha="center",
            va="bottom",
            fontsize=21,
        )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ms=15,
            mec=RED,
            mfc="none",
            mew=2,
            ls="none",
            label="Median ZTF position",
        ),
        Line2D(
            [],
            [],
            marker="+",
            ms=13,
            mew=2,
            color=RED,
            ls="none",
            label=" / ".join(
                sorted({r[0]["position_source"] for r in results if len(r[3])})
            )
            + " position",
        ),
        Line2D([], [], ls="--", color=BLUE, label="Slit edges"),
    ]
    if not any(len(r[3]) for r in results):
        handles = handles[2:]
    elif not any(len(r[3]) > 1 for r in results):
        handles = handles[1:]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=18,
        frameon=False,
        bbox_to_anchor=(0.52, 0.01 / fig.get_figheight()),
    )
    try:
        savefig_light(fig, stem)
    finally:
        plt.close(fig)
