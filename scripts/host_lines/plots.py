"""Review figures for independent ALFOSC emission-line searches."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .search import TERRESTRIAL_WINDOWS

if __package__ == "host_lines":
    from nightly_qc import BLUE, RED, label
    from plot_style import savefig_light, set_plotparams, styled_legend
else:
    from ..nightly_qc import BLUE, RED, label
    from ..plot_style import savefig_light, set_plotparams, styled_legend


def draw(fig, slot, r, a):
    grid = slot.subgridspec(3, 3, height_ratios=[0.7, 1.5, 2.4])
    heading = fig.add_subplot(grid[0, :])
    heading.axis("off")
    full = fig.add_subplot(grid[1, :])
    image, fit, profile = [fig.add_subplot(grid[2, i]) for i in range(3)]
    w, y, e = a["wave_vacuum"], a["counts"], a["sigma"]
    g = r["display_fit"]
    if g:
        centers = g["observed_vacuum_angstrom"]
        center = np.mean(centers)
    else:
        centers = []
        center = w[np.nanargmax(y / e)] if np.isfinite(y / e).any() else np.median(w)
    lo, hi = max(w[0], center - 125), min(w[-1], center + 125)
    # Native rows are a visual context layer only. Keep the actual fit
    # samples and the model on the original rectified grid.
    native = a["preview_counts"]
    good = a["preview_full_mask"]
    full.plot(w, native, lw=1, color=".55")
    full.plot(w, np.where(good, native, np.nan), lw=1, color=BLUE, marker=".", ms=2)
    full.axvspan(lo, hi, color=RED, alpha=0.11)
    for x1, x2 in TERRESTRIAL_WINDOWS:
        full.axvspan(x1, x2, color=".6", alpha=0.2)
    full.set_xlim(w[0], w[-1])
    full.set_ylabel("Counts")
    full.set_xlabel(r"Topocentric vacuum wavelength (\AA)")
    set_plotparams(full, xticks=(500, 100), yticks=None)
    use = (w >= lo) & (w <= hi)
    x = w[use]
    cut = a["image"][use].T
    off = a["offset"]
    finite = cut[np.isfinite(cut)]
    if len(finite):
        vmin, vmax = np.percentile(finite, [3, 99.8])
        image.pcolormesh(
            x,
            off,
            cut,
            shading="nearest",
            cmap="gray_r",
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )
    image.plot(x, a["trace"][use], color=BLUE, lw=1.6, ls="--")
    image.set_ylim(-25, 25)
    image.set_ylabel("Spatial offset (px)")
    image.set_title("2D counts and trace")
    fit.plot(x, native[use], color=".55", lw=1.5)
    fit.plot(
        x,
        np.where(good, native, np.nan)[use],
        color=BLUE,
        marker=".",
        ms=5,
        lw=1.6,
        label="Native",
    )
    trial = a["preview_extract_only"] & use
    if trial.any() or a["preview_extract_only"].any():
        fit.plot(
            w[trial],
            native[trial],
            ls="",
            marker="o",
            ms=5,
            mfc="white",
            mec=".4",
            label="EXTRACT only",
        )
    if g:
        model = np.full_like(w, np.nan)
        model[np.searchsorted(w, g["wave"])] = g["model"]
        fit.plot(x, model[use], color=RED, marker=".", ms=5, lw=2, label="Line model")
        title = g["group"].replace("Halpha_NII", r"H$\alpha$ + [N II]")
        if not g.get("passed", True):
            title += " (rejected)"
        fit.set_title(title)
    else:
        fit.set_title("Review window")
    fit.set_ylabel("Counts")
    for ax in (image, fit):
        for c in centers:
            ax.axvline(c, color="0.45", lw=1, ls=":")
        for x1, x2 in TERRESTRIAL_WINDOWS:
            ax.axvspan(x1, x2, color=".5", alpha=0.16)
        ax.set_xlim(lo, hi)
        ax.set_xlabel(r"Vacuum wavelength (\AA)")
        set_plotparams(ax, xticks=(100, 20), yticks=(10, 2) if ax == image else None)
    prefix = r["display"] + "_" + (g["group"] if g else "") + "_saved_sky_0_0_"
    if prefix + "profile" in a and np.isfinite(a[prefix + "profile"]).sum() >= 39:
        offset = a[prefix + "offset"]
        peak = a[prefix + "profile"]
        continuum = a[prefix + "continuum"]
        profile.set_title("Native spatial profiles")
        names = ["Line excess", "Continuum"]
    else:
        offset = off
        distance = abs(x - center)
        clear = np.ones(len(x), bool)
        for left, right in TERRESTRIAL_WINDOWS:
            clear &= (x <= left) | (x >= right)

        def band(selected):
            if not selected.any():
                return np.full(len(off), np.nan)
            return np.ma.median(np.ma.masked_invalid(cut[:, selected]), axis=1).filled(
                np.nan
            )

        peak = band(clear & (distance < 15))
        continuum = band(clear & (distance > 65))
        profile.set_title("Rectified spatial profiles")
        names = ["Central band", "Sidebands"]
    for z, col, name in zip([peak, continuum], [RED, BLUE], names):
        if np.isfinite(z).any():
            z = (
                z - np.nanmedian(z[abs(offset) > 24])
                if np.isfinite(z[abs(offset) > 24]).any()
                else z
            )
            norm = np.nanmax(abs(z))
            if norm > 0:
                profile.plot(
                    offset, z / norm, color=col, label=name, lw=1.7, marker=".", ms=4
                )
    if not profile.lines:
        profile.text(
            0.5, 0.5, "Insufficient coverage", transform=profile.transAxes, ha="center"
        )
    profile.axvline(0, color=".45", ls="--", lw=1.4)
    profile.set_xlim(-30, 30)
    profile.set_xlabel("Spatial offset (px)")
    profile.set_ylabel("Scaled counts")
    set_plotparams(profile, xticks=(10, 2), yticks=(0.5, 0.1))
    trial = "EXTRACT trial fit" if r["display"] == "trial" else "Full-mask fit"
    title = " / ".join(filter(None, [r["target"], r["raw"], r["placement"], trial]))
    handles = [
        l
        for ax in (fit, profile)
        for l in ax.lines
        if not l.get_label().startswith("_")
    ]
    styled_legend(
        heading,
        handles=handles,
        title=label(title),
        title_fontsize=20,
        ncol=5,
        loc="center",
    )


def save(items, stem):
    fig = plt.figure(figsize=(20, 9 * len(items)), layout="constrained")
    try:
        grid = fig.add_gridspec(len(items), 1)
        for i, (r, path) in enumerate(items):
            with np.load(path, allow_pickle=False) as a:
                draw(fig, grid[i], r, a)
        savefig_light(fig, stem)
    finally:
        plt.close(fig)


def point_trial(product, title, stem):
    fig, ax = plt.subplots(figsize=(17, 5), layout="constrained")
    try:
        for ext, color, name in [
            ("ORIGINAL", BLUE, "Optimal"),
            ("POINT", RED, "Point-source trial"),
        ]:
            data = product[ext].data
            use = (data["wave"] >= 4000) & (data["wave"] <= 9000)
            flux = np.where(data["mask"] & (data["ivar"] > 0), data["flux"], np.nan)
            ax.plot(data["wave"][use], flux[use], color=color, lw=1.25, label=name)
        ax.set_xlim(4000, 9000)
        ax.set_xlabel(r"Vacuum wavelength (\AA)")
        ax.set_ylabel(r"$F_\lambda$ ($10^{-17}$ cgs / \AA)")
        set_plotparams(ax, xticks=(500, 100), yticks=None)
        styled_legend(
            ax,
            title=label(title),
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
        )
        savefig_light(fig, stem)
    finally:
        plt.close(fig)
