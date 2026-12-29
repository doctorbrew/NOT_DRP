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
        ax.plot(x, y, color=color, lw=1.6, ls=ls, marker=".", ms=6)
        ax.fill_between(x, y - err, y + err, color=color, alpha=0.16)


def native(ax, s, w, use, radius, color, label_text=None):
    """Measured detector rows, with open points for extraction rejections."""
    key = f"r{radius}_preview_"
    y = s[key + "counts"]
    trial = use & s[key + "extract_only"]
    ax.plot(w[use], y[use], color=color, lw=1.5, label=label_text, marker=".", ms=3)
    ax.plot(w[trial], y[trial], ls="", marker="o", ms=5, mfc="white", mec=color)


def line_axis(ax, r, half=235):
    center = 6564.61 * (1 + r["seed"])
    for c in [6549.86, 6564.61, 6585.27]:
        ax.axvline(c * (1 + r["seed"]), color=".4", ls=":", lw=1.2)
    bands(ax, center - half, center + half)
    set_plotparams(ax, xticks=(100, 20) if half > 150 else (50, 10), yticks=None)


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
    handles.append(
        Line2D([], [], color=".35", marker="o", mfc="white", label="EXTRACT only")
    )
    heading(fig, grid[0, :], r, handles, title)
    for i in range(2):
        ax = fig.add_subplot(grid[i + 1, :2])
        for j, k in enumerate(("narrow", "combined")):
            if k not in s:
                continue
            val = s[k if i == 0 else k + "_residual"]
            ax.plot(
                w,
                val,
                color=COLORS[j],
                lw=3 - j,
                ls=["-", "--"][j] if not i else "",
                marker="o" if i and not j else ".",
                mfc="none" if i and not j else COLORS[j],
                ms=7 if i and not j else 5,
                zorder=4,
            )
        if i == 0:
            y = s["r10_counts"]
            err = s["r10_sigma"]
            native(ax, s, w, abs(w - center) < 240, 10, ".4")
            use = s["used"]
            ax.errorbar(w[use], y[use], yerr=err[use], fmt=".", color=".18", lw=1, ms=6)
            ax.set_ylabel("Counts / pixel")
            ax.set_title(
                r"Native $\pm10$ px / full-mask test / "
                + r["broad"]["summary"].replace("₂", "2").replace("α", r"$\alpha$")
            )
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(VAC)
            if "narrow" not in s:
                ax.step(w, s["r10_aperture_pixels"], where="mid", color=".22", lw=1.5)
                ax.step(
                    w,
                    s["r10_expected_aperture_pixels"],
                    where="mid",
                    color=".45",
                    ls="--",
                    lw=1.5,
                )
                ax.set_ylim(0, np.max(s["r10_expected_aperture_pixels"]) + 2)
                ax.set_ylabel("Valid pixels")
                ax.set_title("Fit withheld / complete aperture required (dashed)")
            else:
                ax.set_ylabel(r"Residual / $\sigma$")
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
        native(ax, s, w, use, k, color, rf"$\pm{k}$")
    ax.set_ylabel("Counts / pixel")
    ax.set_xlabel(VAC)
    bands(ax, center - 105, center + 105)
    set_plotparams(ax, xticks=(50, 10), yticks=None)
    styled_legend(ax, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))


def sensitivity(fig, slot, r, s):
    tests = r["broad_trials"]
    relaxed = "combined" not in tests["fixed40"]
    key = "EXTRACT_fixed40_" if relaxed else "fixed40_"
    scope = "EXTRACT-only trial" if relaxed else "Full mask"
    grid = slot.subgridspec(3, 2, height_ratios=[0.8, 2, 1.35], width_ratios=[1.55, 1])
    handles = [
        Line2D([], [], color=BLUE, label="Narrow only"),
        Line2D([], [], color=RED, ls="--", label="Broad allowed"),
        Line2D([], [], color=".2", ls="", marker="o", label=HA + " change"),
        Line2D(
            [],
            [],
            color=".2",
            ls="",
            marker="s",
            mfc="white",
            label="[N II] 6585 change",
        ),
    ]
    heading(fig, grid[0, :], r, handles, scope + r" / fixed rest $\sigma=40$ \AA")
    w = s["w"]
    use = s[key + "used"]
    data = "trial_" if relaxed else "r10_"
    for j in range(2):
        ax = fig.add_subplot(grid[j + 1, 0])
        if j == 0:
            ax.errorbar(
                w[use],
                s[data + "counts"][use],
                yerr=s[data + "sigma"][use],
                fmt=".",
                color=".3",
                lw=1,
            )
            ax.set_ylabel("Counts / pixel")
            ax.set_title(r"Identical fitted pixels / $\pm10$ px")
            ax.tick_params(labelbottom=False)
        else:
            ax.axhline(0, color=".5", lw=1)
            ax.set_ylabel(r"Residual / $\sigma$")
            ax.set_xlabel(VAC)
        for name, c, ls, lw in [("narrow", BLUE, "-", 3), ("combined", RED, "--", 2)]:
            ax.plot(
                w,
                s[key + name + ("_residual" if j else "")],
                color=c,
                marker="o" if j and name == "narrow" else ".",
                mfc="none" if j and name == "narrow" else c,
                ms=7 if j and name == "narrow" else 5,
                ls=ls if not j else "",
                lw=lw,
            )
        line_axis(ax, r)
    ax = fig.add_subplot(grid[1:, 1])
    ax.axvline(0, color=".6", ls="--")
    rows = [
        (name, t)
        for name, t in tests.items()
        if "combined" in t and name.startswith("EXTRACT") == relaxed
    ]
    labels = []
    for i, (name, t) in enumerate(rows):
        short = {
            "EXTRACT_only": "Width grid",
            "EXTRACT_fixed40": "Fixed 40",
            "fixed40": "Fixed 40",
            "left": "Shift $-2$",
            "right": "Shift $+2$",
            "nominal": "Width grid",
        }
        labels.append(short.get(name, name.replace("_", " ").capitalize()))
        for j in range(2):
            a, b = [t[m]["counts_Ha_NII6585_broad"][j] for m in ("narrow", "combined")]
            ax.plot(
                b - a,
                i + (-0.12 if j == 0 else 0.12),
                marker="os"[j],
                ms=9,
                color=".18",
                mfc=".18" if not j else "white",
            )
    ax.set_title("Narrow component / fitted trials")
    ax.set_xlabel("Change in integrated counts")
    ax.set_ylim(len(rows) - 0.4, -0.6)
    set_plotparams(ax, xticks=None, yticks=None)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", which="minor", left=False, right=False)


def along_slit(fig, slot, r, s):
    info = r["slit"]
    w, x = s["slit_wave"], s["slit_offset"]
    centers = s["slit_slice_centers"]
    handles = [
        Line2D([], [], color=BLUE, label="Negative offset"),
        Line2D([], [], color=RED, label="Positive offset"),
        Line2D([], [], color=".2", label="Trace"),
        Line2D(
            [], [], marker="o", ls="", color=".5", mfc="white", label="EXTRACT only"
        ),
    ]
    grid = slot.subgridspec(4, 1, height_ratios=[0.85, 2.75, 1.8, 1.8])
    heading(fig, grid[0], r, handles, HA + rf" along the slit / $z={r['seed']:.5f}$")
    trial = "slit_trial_image" in s
    top = grid[1].subgridspec(1, 3 if trial else 2)
    images = [("slit_", "Full mask")]
    if trial:
        images.append(("slit_trial_", "EXTRACT trial"))
    values = np.concatenate([s[k + "image"].ravel() for k, _ in images])
    scale = np.nanpercentile(abs(values), 99.5) if np.isfinite(values).any() else 1
    for j, (k, title) in enumerate(images):
        ax = fig.add_subplot(top[j])
        ax.pcolorfast(
            pixel_edges(w),
            pixel_edges(x),
            np.ma.masked_invalid(s[k + "image"].T),
            cmap="gray_r",
            vmin=-0.4 * scale,
            vmax=scale,
        )
        for v in centers[:-1] + info["slice_width_px"] / 2:
            ax.axhline(v, color=".6", ls=":", lw=1)
        ax.axhline(0, color="white", lw=1.5, ls="--")
        for sign, c in [(-1, BLUE), (1, RED)]:
            ax.axvline(
                info["center_A"] + sign * info["halfwidth_A"],
                ls="--",
                color=".2",
                lw=1.3,
            )
            ax.axhline(sign * 5, color=c, lw=1.4)
        ax.set_title(title + " / continuum removed")
        ax.set_xlabel(VAC)
        if j == 0:
            ax.set_ylabel("Trace offset (px)")
        bands(ax, w[0], w[-1])
        ax.set_ylim(x[0] - 0.5, x[-1] + 0.5)
        set_plotparams(ax, xticks=(50, 10), yticks=(5, 1), grid=False)
    ax = fig.add_subplot(top[-1])
    prof = s["slit_profile"]
    ax.errorbar(prof, x, xerr=s["slit_error"], color=".15", lw=1.4, fmt=".-", ms=8)
    if trial:
        m = ~np.isfinite(prof)
        ax.errorbar(
            s["slit_trial_profile"][m],
            x[m],
            xerr=s["slit_trial_error"][m],
            fmt="o",
            ms=5,
            mfc="white",
            color=".5",
            lw=1,
        )
    cont = s["slit_continuum"]
    ax.plot(cont, x, color=".4", lw=1.6, ls="--", label="Continuum")
    core = (abs(x) <= 2.5) & np.isfinite(prof)
    psf = s["slit_psf"]
    if core.sum() >= 3 and np.isfinite(psf).all() and prof[core].sum() > 0:
        ax.plot(
            psf * prof[core].sum() / psf[core].sum(),
            x,
            color=".15",
            lw=2,
            ls=":",
            label="PSF",
        )
    ax.axhline(0, color=".45", lw=1)
    ax.set_ylim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_title("Core excess / spatial pixel")
    ax.set_xlabel("Integrated counts")
    set_plotparams(ax, xticks=None, yticks=(5, 1))
    styled_legend(ax, loc="upper right", ncol=2)
    bottom = grid[2:].subgridspec(2, 2)
    for j in range(4):
        ax = fig.add_subplot(bottom[j])
        ax.axhline(0, color=".5", lw=0.8)
        indices = [(3, ".18")] if j == 0 else [(3 - j, BLUE), (3 + j, RED)]
        for idx, c in indices:
            y = s["slit_spectra"][idx]
            err = s["slit_sigma"][idx]
            if trial:
                m = ~np.isfinite(y)
                extra = s["slit_trial_spectra"][idx]
                ax.plot(w, np.where(m, extra, y), lw=1.1, color=c, alpha=0.55)
                ax.plot(w[m], extra[m], marker="o", ls="", mfc="white", mec=c, ms=5)
            ax.plot(w, y, color=c, lw=1.7, marker=".", ms=5)
            ax.fill_between(w, y - err, y + err, color=c, alpha=0.15)
        ax.set_title(" / ".join("$%+.1f$ px" % centers[idx] for idx, _ in indices))
        if j % 2 == 0:
            ax.set_ylabel("Mean excess (counts)")
        if j >= 2:
            ax.set_xlabel(VAC)
        line_axis(ax, r, 98)


def pair(fig, slot, r, s):
    result = r["comparison"]
    grid = slot.subgridspec(3, 2, height_ratios=[0.8, 2, 1.3])
    heading(
        fig,
        grid[0, :],
        r,
        [
            Line2D([], [], color=BLUE, label="Trace"),
            Line2D([], [], color=RED, label="Nearby peak"),
        ],
        HA + " + [N II] / paired apertures",
    )
    for j, c in enumerate((BLUE, RED)):
        key = f"pair_fit_{j}_"
        w = s["w"]
        use = np.searchsorted(w, s[key + "wave"])
        model = np.full(len(w), np.nan)
        model[use] = s[key + "model"]
        ax = fig.add_subplot(grid[1, j])
        ax.errorbar(w[use], s[key + "flux"], yerr=s[key + "sigma"], fmt=".", color=".2")
        ax.plot(w, model, color=c, lw=2, marker=".")
        width = result["fits"][j]["observed_fwhm_kms"]
        ax.set_title(r"Observed FWHM $%.0f$ km s$^{-1}$" % width)
        ax.set_ylabel("Counts / pixel")
        ax.tick_params(labelbottom=False)
        line_axis(ax, r, 145)
        ax = fig.add_subplot(grid[2, j])
        ax.axhline(0, color=".5", lw=0.8)
        ax.plot(w[use], (s[key + "flux"] - model[use]) / s[key + "sigma"], ".", color=c)
        ax.set_ylabel(r"Residual / $\sigma$")
        ax.set_xlabel(VAC)
        line_axis(ax, r, 145)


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
        # A telluric mask may cover one [N II] line while leaving the
        # H-alpha core measurable. Use the same band on both sky passes.
        band = "blend"
        counts = row["valid_columns"]
        if (
            group == "Halpha_NII"
            and not counts["pre_blend"]
            and not counts["post_blend"]
            and counts["pre_core"]
            and counts["post_core"]
        ):
            band = "core"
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
            side = s[f"{key}{mode}_{band}_sideband_mask"].mean(axis=1) > 0.5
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
        if band == "core":
            ax.set_title(HA + " core only / incomplete blend")
        for mode, color in [("pre", BLUE), ("post", RED)]:
            profile(ax, s, group, mode, band, color)
        if not ax.lines:
            ax.text(0.5, 0.65, "Incomplete window", transform=ax.transAxes, ha="center")
            ax.tick_params(labelleft=False)
        ax.axvline(0, color=".5", ls=":", lw=1.2)
        ax.set_xlim(-30, 30)
        ax.set_ylabel("Excess counts")
        if i == len(r["groups"]):
            ax.set_xlabel("Trace offset (px)")
        set_plotparams(ax, xticks=(10, 2), yticks=None)


def emission(fig, slot, r, s):
    grid = slot.subgridspec(5, 2, height_ratios=[0.85, 2.6, 2.6, 1.6, 2.5])
    heading(
        fig,
        grid[0, :],
        r,
        [
            Line2D([], [], color=".2", drawstyle="steps-mid", label="Data"),
            Line2D([], [], color=BLUE, label="Single width"),
            Line2D([], [], color=RED, label="Gaussian wings"),
            Line2D([], [], color=RED, ls="--", label="Exponential wings"),
        ],
        HA + " + [N II] / seven-pixel apertures",
    )
    info = r["emission"]
    w = s["w"]
    center = 6564.61 * (1 + r["seed"])
    for j, (name, title) in enumerate(
        [
            ("minus", "Negative flank"),
            ("plus", "Positive flank"),
            ("trace", "Trace"),
            ("contrast", "Trace minus mean flank"),
        ]
    ):
        fit = info["fits"][name]
        k = "em_" + name
        ax = fig.add_subplot(grid[1 + j // 2, j % 2])
        y, err = s[k], s[k + "_err"]
        region = abs(w - center) < 112
        x = w[region]
        ax.step(x, y[region], where="mid", color=".2", lw=1.5)
        ax.fill_between(
            x, (y - err)[region], (y + err)[region], step="mid", color=".5", alpha=0.2
        )
        for c in (6549.86, 6564.61, 6585.27):
            ax.axvline(c * (1 + r["seed"]), color=".46", ls=":", lw=1)
        if "best" in fit:
            for suffix, color, ls in [
                ("_narrow", BLUE, "-"),
                ("_gaussian", RED, "-"),
                ("_exponential", RED, "--"),
            ]:
                ax.plot(x, s[k + suffix][region], color=color, lw=2, ls=ls)
            title += r" / $\Delta\chi^2 = %.1f$" % fit["delta"]
        ax.set_title(title, fontsize=21)
        ax.set_ylabel("Counts per pixel")
        bands(ax, center - 110, center + 110)
        set_plotparams(ax, xticks=(50, 10), yticks=None)
        if j >= 2:
            ax = fig.add_subplot(grid[3, j % 2])
            ax.axhline(0, color=".5", lw=1)
            if "best" in fit:
                for suffix, color in [("_narrow", BLUE), ("_" + fit["best"], RED)]:
                    ax.step(
                        x,
                        ((y - s[k + suffix]) / err)[region],
                        where="mid",
                        color=color,
                        lw=1.6,
                    )
            ax.set_ylabel(r"Residual ($\sigma$)")
            ax.set_xlabel(VAC)
            bands(ax, center - 110, center + 110)
            set_plotparams(ax, xticks=(50, 10), yticks=None)
    for j, name in enumerate(("He II 4686", "C IV 5801/5812")):
        ax = fig.add_subplot(grid[4, j])
        c, left, right = info["windows"][name]
        rest = w / (1 + r["seed"])
        m = (rest >= left[0] - 5) & (rest <= right[1] + 5)
        line = info["features"][name]["contrast"]
        y = s["em_contrast"]
        ax.step(rest[m], y[m], where="mid", color=".2", lw=1.6)
        for lo, hi in (left, right):
            ax.axvspan(lo, hi, color=".45", alpha=0.15, lw=0)
        ax.axvline(c, color=".4", ls=":", lw=1.5)
        if "continuum" in line:
            a, b = line["continuum"]
            ax.plot(rest[m], a + b * (rest[m] - c), color=".4", ls="--", lw=1.5)
        else:
            name += " / incomplete"
        ax.set_title(name + " window / trace minus mean flank", fontsize=20)
        ax.set_xlim(left[0] - 5, right[1] + 5)
        ax.set_xlabel(r"Conditional rest wavelength (\AA)")
        ax.set_ylabel("Counts per pixel")
        set_plotparams(ax, xticks=(50, 10), yticks=None)


def components(fig, slot, r, s):
    grid = slot.subgridspec(7, 1, height_ratios=[0.85, 1.3, 1.3, 1.3, 1.3, 2.1, 2.6])
    w = s["w"]
    heading(
        fig,
        grid[0],
        r,
        [
            Line2D([], [], color=BLUE, label="Point model"),
            Line2D([], [], color=RED, label="Extended model"),
            Line2D(
                [], [], color=".35", marker="x", ls="", label="CR mask within 10 px"
            ),
        ],
        "Spatial decomposition",
    )
    for j, (key, title) in enumerate(
        [
            ("input", "Input"),
            ("point", "Point"),
            ("extended", "Extended"),
            ("residual", "Residual"),
        ],
        1,
    ):
        ax = fig.add_subplot(grid[j])
        image(ax, w, np.arange(-28, 29), s["component_" + key])
        ax.set_ylabel(title + " (px)")
        ax.set_xlim(w[0], w[-1])
        ax.set_ylim(-28, 28)
        set_plotparams(ax, xticks=(1000, 200), yticks=(20, 5))
    ax = fig.add_subplot(grid[5])
    for key, color in (("point", BLUE), ("extended", RED)):
        ax.step(w, s["inner_" + key], where="mid", color=color, lw=1.3)
    for run in r["cr_runs"]:
        ax.plot(
            (run["lo"] + run["hi"]) / 2,
            0.94,
            color=".35",
            marker="x",
            transform=ax.get_xaxis_transform(),
            ms=6,
        )
    ax.set_ylabel(r"Counts within $\pm5$ px")
    ax.set_xlabel(VAC)
    ax.set_xlim(w[0], w[-1])
    set_plotparams(ax, xticks=(1000, 200), yticks=None)


    slices=grid[6].subgridspec(1,3)
    wave0 = 6564.61*(1+r["seed"]) if r["seed"] is not None else None
    if wave0 and w.min()+120<wave0<w.max()-120:
        windows=[("Blue continuum",wave0-100,30),("H-alpha blend",wave0,30),("Red continuum",wave0+100,30)]
    else:
        windows=[(rf"{int(c)} $\mathrm{{\AA}}$",c,200) for c in np.quantile(w,[.2,.5,.8])]
    for i,(label_text,c,half) in enumerate(windows):
        ax=fig.add_subplot(slices[i])
        use=abs(w-c)<=half
        for key,color in (("input",".45"),("point",BLUE),("extended",RED)):
            a=np.ma.masked_invalid(s["component_"+key][use])
            ax.plot(np.arange(-28,29),np.ma.median(a,axis=0),color=color,lw=1.6)
        ax.set_title(label_text)
        ax.set_xlabel("Offset (px)")
        if not i: ax.set_ylabel("Counts")
        set_plotparams(ax,xticks=(20,5),yticks=None)


def panels(r):
    yield "Detector", detector, 10
    if r.get("components", {}).get("rows"):
        yield "Components", components, 16
    if r["seed"] is not None:
        yield "Halpha", shapes, 10
        if "best" in r.get("emission", {}).get("fits", {}).get("contrast", {}):
            yield "Emission", emission, 16
        if r.get("slit", {}).get("slices"):
            yield "Slit", along_slit, 14
        if any(
            "combined" in r["broad_trials"].get(t, {})
            for t in ("fixed40", "EXTRACT_fixed40")
        ):
            yield "Sensitivity", sensitivity, 9
        if "fits" in r["comparison"]:
            yield "Pair", pair, 8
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
