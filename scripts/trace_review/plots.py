"""Native masks and rectified topocentric vacuum views of the selected trace."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from . import TERRESTRIAL_WINDOWS, pixel_edges

if __package__ == "trace_review":
    from plot_style import savefig_light, set_plotparams, styled_legend, HIROSHIGE
    from nightly_qc import label, RED, BLUE
else:
    from ..plot_style import savefig_light, set_plotparams, styled_legend, HIROSHIGE
    from ..nightly_qc import label, RED, BLUE

VAC = r"Vacuum wavelength (\AA)"
HA = r"H$\alpha$"
COLORS = [HIROSHIGE(v) for v in (0.04, 0.95, 0.75, 0.22)]


def heading(fig, slot, r, handles, title):
    ax = fig.add_subplot(slot)
    ax.axis("off")
    text = label(" / ".join(filter(None, [r["target"], r["raw"], r["placement"]])))
    styled_legend(
        ax,
        handles=handles,
        title=text + " / " + title,
        title_fontsize=20,
        ncol=len(handles),
        loc="center",
    )


def image(ax, x, y, v):
    a = v[np.isfinite(v)]
    if not len(a):
        return
    low, high = np.percentile(a, [2, 99.8])
    ax.pcolorfast(
        pixel_edges(x),
        pixel_edges(y),
        np.ma.masked_invalid(v.T),
        cmap="gray_r",
        vmin=low,
        vmax=high,
    )


def bands(ax, lo, hi):
    for l, h in TERRESTRIAL_WINDOWS:
        if h > lo and l < hi:
            ax.axvspan(l, h, color=".45", alpha=0.21, lw=0)
    ax.set_xlim(lo, hi)


def detector(fig, slot, r, s):
    grid = slot.subgridspec(4, 1, height_ratios=[0.85, 2, 2, 1.5])
    w = s["w"]
    tr = s["trace"]
    n = s["pre"].shape[1]
    handles = [
        Line2D([], [], color=BLUE, ls="--", label="Boxcar edges"),
        Line2D([], [], color=RED, label="Trace"),
        Line2D([], [], color=RED, marker="x", ls="", label="CR"),
        Line2D([], [], color=BLUE, marker=".", ls="", label="EXTRACT"),
    ]
    if r["sky_passes"]:
        handles.append(
            Line2D(
                [], [], color=".25", marker="o", mfc="none", ls="", label="Pre-trace CR"
            )
        )
    heading(fig, grid[0], r, handles, "Detector")
    for i, (name, title) in enumerate(
        [
            ("pre", "Before sky"),
            ("post", "Saved sky subtracted"),
            ("mask", "Final flags"),
        ],
        1,
    ):
        ax = fig.add_subplot(grid[i])
        if i < 3:
            image(ax, w, np.arange(n), s[name])
            for j in range(len(r["neighbours"])):
                other = s[f"other{j}"]
                ax.plot(w, other, color=".4", ls=":", lw=1.2)
                for side in (-1, 1):
                    ax.plot(
                        w,
                        other + side * r["neighbours"][j]["radius"],
                        color=".4",
                        lw=0.8,
                    )
            ax.plot(w, tr, color=RED, lw=1)
            for side in (-1, 1):
                ax.plot(w, tr + side * r["box_radius_px"], color=BLUE, ls="--", lw=1)
        else:
            if r["sky_passes"]:
                sky = s[f"sky_input_{r['sky_passes']-1}"]
                ax.pcolorfast(
                    pixel_edges(w),
                    np.arange(n + 1) - 0.5,
                    sky.T.astype(float),
                    cmap="Greys",
                    vmin=0,
                    vmax=4,
                )
                rows, cols = np.where(s["cosmic_0"])
                ax.scatter(
                    s["native_wave"][rows, cols],
                    cols,
                    facecolors="none",
                    edgecolors=".2",
                    s=30,
                    lw=0.6,
                    rasterized=True,
                )
                title += " / grey shows last global sky input"
            for bit, color, marker in [(256, BLUE, "."), (2, RED, "x")]:
                rows, cols = np.where((s["mask"] & bit) > 0)
                ax.scatter(
                    s["native_wave"][rows, cols],
                    cols,
                    c=color,
                    marker=marker,
                    s=13,
                    lw=0.7,
                    rasterized=True,
                )
            ax.set_xlabel(VAC)
        ax.set_title(title)
        ax.set_ylabel("DET01 (px)")
        ax.set_xlim(w[0], w[-1])
        ax.set_ylim(0, n)
        set_plotparams(ax, xticks=(500, 100), yticks=(100, 20))
        if i < 3:
            ax.tick_params(labelbottom=False)


def profile(ax, s, group, mode, band, color, ls="-"):
    prefix = group + "_" + mode + "_" + band
    y = s[prefix + "_profile"]
    x = s[group + "_offset"]
    err = np.sqrt(s[prefix + "_profile_variance"])
    if np.isfinite(y).any():
        ax.plot(x, y, color=color, lw=1.6, ls=ls)
        ax.fill_between(x, y - err, y + err, color=color, alpha=0.16)


def shapes(fig, slot, r, s):
    grid = slot.subgridspec(
        3, 3, height_ratios=[0.9, 2, 1.7], width_ratios=[1, 1, 1.25]
    )
    w = s["w"]
    center = 6564.61 * (1 + r["seed"])
    lo, hi = center - 240, center + 240
    title = HA + " / " + r["basis"] + rf" / $z={r['seed']:.5f}$"
    handles = [
        Line2D([], [], color=c, label=t)
        for c, t in zip(
            COLORS, ("Narrow / core", "With broad term", "Blue wing", "Red wing")
        )
    ]
    heading(fig, grid[0, :], r, handles, title)
    for i in range(2):
        ax = fig.add_subplot(grid[i + 1, :2])
        for j, k in enumerate(("narrow", "combined")):
            if k not in s:
                continue
            val = s[k if i == 0 else k + "_residual"]
            ax.plot(w, val, color=COLORS[j], lw=3 - j, ls=["-", "--"][j])
        if i == 0:
            y = s["r10_counts"]
            err = s["r10_sigma"]
            use = abs(w - center) < 240
            ax.plot(w[use], y[use], color=".23", lw=1.2, zorder=1)
            ax.fill_between(
                w[use], (y - err)[use], (y + err)[use], color=".45", alpha=0.2, zorder=0
            )
            ax.set_ylabel("Counts / pixel")
            ax.set_title(r"Full mask / $\pm10$ px / " + r["broad"]["reason"])
            ax.tick_params(labelbottom=False)
        else:
            ax.set_ylabel(r"Residual / $\sigma$")
            ax.set_xlabel(VAC)
            if "narrow" not in s:
                ax.text(0.5, 0.72, "Fit withheld", ha="center", transform=ax.transAxes)
            ax.axhline(0, color=".55", lw=0.8)
        for c in [6549.86, 6564.61, 6585.27]:
            ax.axvline(c * (1 + r["seed"]), color=".4", ls=":", lw=1.2)
        bands(ax, lo, hi)
        set_plotparams(ax, xticks=(100, 20), yticks=None)
    ax = fig.add_subplot(grid[1, 2])
    if "Halpha_NII_offset" in s:
        for j, name in [(0, "core"), (2, "blue"), (3, "red")]:
            profile(ax, s, "Halpha_NII", "post", name, COLORS[j])
        key = "Halpha_NII_post_core_"
        ax.plot(
            s["Halpha_NII_offset"],
            np.where(
                np.isfinite(s[key + "profile"]),
                s[key + "continuum"] * s[key + "line_mask"].sum(0),
                np.nan,
            ),
            color=".4",
            ls="--",
            lw=1.5,
        )
    if not any(np.isfinite(l.get_ydata()).any() for l in ax.lines):
        ax.text(
            0.5, 0.7, "Incomplete spatial coverage", transform=ax.transAxes, ha="center"
        )
    ax.axvline(0, color=".5", lw=1, ls=":")
    ax.set_title("Core, wings and continuum (dashed)")
    ax.set_xlim(-30, 30)
    ax.set_ylabel("Summed counts")
    ax.set_xlabel("Trace offset (px)")
    set_plotparams(ax, xticks=(10, 2), yticks=None)
    ax = fig.add_subplot(grid[2, 2])
    for k, color in zip((6, 10, 20), COLORS):
        use = abs(w - center) < 105
        ax.plot(w[use], s[f"r{k}_counts"][use], color=color, lw=1.6, label=rf"$\pm{k}$")
    ax.set_ylabel("Counts / pixel")
    ax.set_xlabel(VAC)
    bands(ax, center - 105, center + 105)
    set_plotparams(ax, xticks=(50, 10), yticks=None)
    styled_legend(ax, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))


def groups(fig, slot, r, s):
    grid = slot.subgridspec(
        len(r["groups"]) + 1, 3, height_ratios=[0.85] + [2.2] * len(r["groups"])
    )
    heading(
        fig,
        grid[0, :],
        r,
        [
            Line2D([], [], color=BLUE, label="Before sky"),
            Line2D([], [], color=RED, label="Saved sky subtracted"),
        ],
        rf"Conditional windows / $z={r['seed']:.5f}$",
    )
    for i, row in enumerate(r["groups"], 1):
        group = row["group"]
        key = group + "_"
        region = s[key + "rows"]
        cols = s[key + "cols"]
        w = s["w"][region]
        x = s[key + "offset"]
        cen = row["center"]
        half = max(100, max(abs(np.array(row["components"]) - cen)) + 55)
        lo, hi = cen - half, cen + half
        for j, mode in enumerate(("pre", "post")):
            ax = fig.add_subplot(grid[i, j])
            image(ax, w, x, s[mode][region][:, cols])
            ax.plot(
                w,
                s["trace"][region] - cols[0] + x[0],
                color=BLUE if j == 0 else RED,
                lw=1.2,
                ls="--",
            )
            for c in row["components"]:
                ax.axvline(c, color=".4", ls=":", lw=1)
            side = s[key + mode + "_blend_sideband_mask"].mean(axis=1) > 0.5
            ax.fill_between(w, -29, -26, where=side, color=".45", step="mid")
            bands(ax, lo, hi)
            ax.set_ylim(-30, 30)
            if j == 0:
                ax.set_ylabel(
                    dict(
                        Halpha_NII=HA + "+[N II]",
                        Hbeta=r"H$\beta$",
                        Hgamma=r"H$\gamma$",
                        OIII="[O III]",
                        SII="[S II]",
                        OII="[O II]",
                    )[group]
                    + " (px)"
                )
            if i == len(r["groups"]):
                ax.set_xlabel(VAC)
            set_plotparams(ax, xticks=(100, 20), yticks=(20, 5))
        ax = fig.add_subplot(grid[i, 2])
        for mode, color in [("pre", BLUE), ("post", RED)]:
            profile(ax, s, group, mode, "blend", color)
        if not ax.lines:
            ax.text(0.5, 0.65, "Incomplete window", transform=ax.transAxes, ha="center")
            ax.tick_params(labelleft=False)
        ax.axvline(0, color=".5", ls=":", lw=1.2)
        ax.set_xlim(-30, 30)
        ax.set_ylabel("Excess counts")
        if i == len(r["groups"]):
            ax.set_xlabel("Trace offset (px)")
        set_plotparams(ax, xticks=(10, 2), yticks=None)


def panels(r):
    yield "Detector", detector, 10
    if r["seed"] is not None:
        yield "Halpha", shapes, 9
    if r["groups"]:
        yield "Windows", groups, 2 + 3.1 * len(r["groups"])


def save(items, stem, day=None):
    total = max(sum(height for _, _, height in panels(r)) for r, _ in items)
    ncols = min(2, len(items))
    nrows = (len(items) + ncols - 1) // ncols
    if day:
        fig = plt.figure(figsize=(19 * ncols, total * nrows + 1), layout="constrained")
        fig.suptitle("NOT/ALFOSC / Trace review / " + day, fontsize=24)
        slots = fig.add_gridspec(nrows, ncols)
    try:
        for i, (r, path) in enumerate(items):
            with np.load(path, allow_pickle=False) as data:
                plots = list(panels(r))
                if day:
                    grid = slots[i].subgridspec(
                        len(plots), 1, height_ratios=[h for _, _, h in plots]
                    )
                for j, (name, draw, h) in enumerate(plots):
                    if day:
                        draw(fig, grid[j], r, data)
                    else:
                        fig = plt.figure(figsize=(19, h), layout="constrained")
                        try:
                            draw(fig, fig.add_gridspec(1, 1)[0], r, data)
                            savefig_light(fig, stem / name)
                        finally:
                            plt.close(fig)
        if day:
            savefig_light(fig, stem)
    finally:
        if day:
            plt.close(fig)
