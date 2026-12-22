"""Common renderers for individual and nightly ALFOSC review panels."""

import numpy as np
from matplotlib.lines import Line2D

if __package__:
    from .nightly_qc import BLUE, RED, BANDS, label
    from .plot_style import HIROSHIGE_R, set_plotparams, styled_legend
else:
    from nightly_qc import BLUE, RED, BANDS, label
    from plot_style import HIROSHIGE_R, set_plotparams, styled_legend

WAVE = r"Vacuum wavelength (\AA)"


def legend(ax, title, handles):
    styled_legend(
        ax,
        handles=handles,
        loc="center",
        ncol=min(5, len(handles)),
        title=label(title),
        title_fontsize=20,
    )


def arc(axes, heading, title, payload):
    x, y, lines, delta, good, ids = payload
    edges = np.linspace(x.min(), x.max(), 4)
    for col, (lo, hi) in enumerate(zip(edges, edges[1:])):
        top, bottom = axes[:, col]
        use = (x >= lo) & (x <= hi)
        top.plot(x[use], y[use], lw=1, color="0.2")
        bottom.axhline(0, color="0.4", ls=":", lw=1)
        for mask, color, marker in ((good, BLUE, "o"), (~good, RED, "x")):
            use = (lines >= lo) & (lines <= hi) & mask
            for line in lines[use]:
                top.axvline(line, color=color, lw=1, ls="--", alpha=0.7)
            bottom.plot(
                lines[use],
                delta[use],
                marker=marker,
                lw=0,
                ms=8,
                mfc="white",
                mew=1.6,
                color=color,
            )
        # Label the strongest separated IDs. The table retains every line.
        candidates = np.flatnonzero(
            good & (lines > lo + 0.16 * (hi - lo)) & (lines < hi - 0.16 * (hi - lo))
        )
        strongest = sorted(
            candidates, key=lambda i: np.interp(lines[i], x, y), reverse=True
        )
        labels = []
        for i in strongest:
            if all(abs(lines[i] - other) > 0.35 * (hi - lo) for other in labels):
                top.text(
                    lines[i],
                    0.93,
                    rf"{ids[i]['ion']} {lines[i]:.0f}",
                    ha="center",
                    va="top",
                    transform=top.get_xaxis_transform(),
                    fontsize=16,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1),
                )
                labels.append(lines[i])
        top.margins(y=0.25)
        for ax in (top, bottom):
            ax.set_xlim(lo, hi)
            set_plotparams(ax, xticks=(500, 100), yticks=None)
        bottom.set_xlabel(WAVE)
    axes[0, 0].set_ylabel("Lamp counts")
    axes[1, 0].set_ylabel(r"Fit minus ID (\AA)")
    legend(
        heading,
        title,
        [
            Line2D([], [], color="0.2", label="Arc"),
            Line2D([], [], color=BLUE, marker="o", mfc="white", label="Used ID"),
            Line2D([], [], color=RED, marker="x", label="Rejected ID"),
        ],
    )


def sky(axes, heading, title, payload):
    info, series = payload
    for (ax, zoom), line, (x, y, r) in zip(axes.T, info["lines"], series):
        ax.axhline(0, lw=1, ls=":", color=".4")
        ax.axvline(0, lw=1.4, ls="--", color=".25")
        (a,) = ax.plot(x, y, color=BLUE, label="Off-trace sky")
        (b,) = ax.plot(x, r, color=RED, label="After sky subtraction")
        m = line["measurement"]
        value = (
            "unresolved"
            if not m
            else rf"{m['offset_A']:+.2f} $\pm$ {m['formal_error_A']:.2f}"
        )
        ax.set_title(rf"[O I] {line['vacuum_A']:.2f} \,\AA\ / {value}")
        zoom.plot(x, r, color=RED)
        zoom.axhline(0, lw=1, ls=":", color=".4")
        zoom.axvline(0, lw=1.4, ls="--", color=".25")
        zoom.set_xlabel(r"Offset (\AA)")
        zoom.set_xlim(-30, 30)
        set_plotparams(zoom, xticks=(15, 5), yticks=None)
        ax.set_xlim(-30, 30)
        set_plotparams(ax, xticks=(15, 5), yticks=None)
    axes[0, 0].set_ylabel("Median counts")
    axes[1, 0].set_ylabel("Residual counts")
    legend(
        heading,
        title,
        [a, b, Line2D([], [], color=".25", ls="--", label="Vacuum reference")],
    )


def spectra(axes, heading, title, payload):
    curves, fluxed = payload
    colors = (
        [BLUE, RED]
        if len(curves) == 2
        else HIROSHIGE_R(np.r_[np.linspace(0.0, 0.33, len(curves) - 1), 1.0])
    )
    for ax, (lo, hi) in zip(axes[0], BANDS):
        handles = []
        for (name, x, y), color in zip(curves, colors):
            use = (x >= lo) & (x <= hi)
            # Retain masked samples as gaps even if their wavelength is invalid.
            if use.any():
                use = slice(np.flatnonzero(use)[0], np.flatnonzero(use)[-1] + 1)
            (line,) = ax.plot(
                x[use],
                y[use],
                color=color,
                lw=1.5 if name == "Coadd" else 1,
                label=label(name),
            )
            handles.append(line)
        ax.set_xlim(lo, hi)
        ax.set_xlabel(WAVE)
        set_plotparams(ax, xticks=(500, 100), yticks=None)
    axes[0, 0].set_ylabel(r"$F_\lambda$ ($10^{-17}$ cgs / \AA)" if fluxed else "Counts")
    legend(heading, title, handles)


def point(ax, x, y, e, color, marker="o"):
    ax.errorbar(
        x,
        y,
        yerr=e,
        fmt="none",
        ecolor=color,
        elinewidth=0.7,
        capsize=3,
        capthick=0.5,
        alpha=0.4,
        zorder=1,
    )
    ax.plot(x, y, marker=marker, ms=10, lw=0, mfc="white", mec=color, mew=1.8, zorder=4)


def photometry(axes, heading, title, payload):
    report, points = payload
    delta = axes[0, 2]
    delta.axhline(0, lw=1, color="0.4", ls="--")
    measured = False
    for index, band in enumerate("gr"):
        ax = axes[0, index]
        b = report["bands"][band]
        ref = b["photometry"]
        ax.axvline(0, color="0.4", ls=":", lw=1)
        for t, f, s in points[band]:
            point(ax, t, -2.5 * np.log10(f / 3631e6), 2.5 / np.log(10) * s / f, BLUE)
        if "synthetic_ab" in b:
            point(ax, 0, b["synthetic_ab"], b["diag_err_mag"], RED, "s")
        if "delta_mag" in b:
            point(
                delta,
                index,
                b["delta_mag"],
                np.hypot(b["diag_err_mag"], ref["err_mag"]),
                RED,
            )
            measured = True
        ax.set_title("ZTF " + band)
        ax.set_xlabel("Days from spectrum")
        ax.set_xlim(-13, 13)
        if not points[band]:
            ax.text(
                0.5,
                0.83,
                "No Fink detections in window",
                ha="center",
                transform=ax.transAxes,
            )
        lo, hi = ax.get_ylim()
        if hi - lo < 0.5:
            mid = (lo + hi) / 2
            lo, hi = mid - 0.25, mid + 0.25
        ax.set_ylim(hi, lo)
        set_plotparams(ax, xticks=(5, 1), yticks=None)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        if not points[band] and "synthetic_ab" not in b:
            ax.set_yticks([])
    axes[0, 0].set_ylabel("AB magnitude")
    delta.set_xlim(-0.5, 1.5)
    delta.set_title("Spectrum minus ZTF")
    delta.set_ylabel(r"$\Delta m$ (mag)")
    set_plotparams(delta, xticks=(1, 0.5), yticks=None)
    delta.set_xticks([0, 1], ["g", "r"])
    if not measured:
        delta.set_yticks([])
        delta.text(
            0.5, 0.75, "Comparison withheld", ha="center", transform=delta.transAxes
        )
    legend(
        heading,
        title,
        [
            Line2D(
                [],
                [],
                color=BLUE,
                marker="o",
                mfc="white",
                ls="",
                label="Fink ZTF nightly mean",
            ),
            Line2D(
                [], [], color=RED, marker="s", mfc="white", ls="", label="Synthetic"
            ),
        ],
    )


def slit_loss(axes, heading, title, payload):
    """Stellar fit, chromatic displacement and transmission at the observed peak."""
    info, (radius, profile) = payload
    psf, shift, throughput = axes[0]
    f, beta = info["seeing_as"], info["beta"]
    r = np.linspace(0, 2.5, 151)
    model = (1 + 4 * np.expm1(np.log(2) / beta) * (r / f) ** 2) ** (-beta)
    psf.plot(radius, profile, "o", ms=6, mfc="white", color=BLUE)
    psf.plot(r, model, color=RED)
    psf.set_title(
        rf"{len(info['stars'])} stars / FWHM {f:.2f}$^{{\prime\prime}}$ / $\beta={beta:.2f}$"
    )
    psf.set_xlabel("Radius (arcsec)")
    psf.set_ylabel("Relative intensity")
    psf.set_xlim(0, 2.5)
    set_plotparams(psf, xticks=(0.5, 0.1), yticks=None)

    wave = info["wave_A"]
    shift.plot(wave, info["dar_as"], color=BLUE)
    shift.axhline(0, color=".45", lw=1, ls=":")
    shift.set_title(
        rf"$X={info['airmass_mid']:.2f}$ / $q-\mathrm{{PA}}={info['relative_pa_deg']:+.1f}^\circ$"
    )
    shift.set_ylabel("Across-slit DAR (arcsec)")
    bound = 1.15 * max(0.05, max(map(abs, info["dar_as"])))
    shift.set_ylim(-bound, bound)
    throughput.plot(wave, 100 * np.array(info["centered"]), color=BLUE, ls="--")
    throughput.plot(wave, 100 * np.array(info["transmission"]), color=RED)
    throughput.set_title(
        rf"Slit {info['width_as']:.2f}$^{{\prime\prime}}$ / offset {info['offset_as']:+.2f}$^{{\prime\prime}}$"
    )
    throughput.set_ylabel(r"Transmission (\%)")
    throughput.set_ylim(0, 102)
    for ax in (shift, throughput):
        ax.set_xlim(wave[0], wave[-1])
        ax.set_xlabel(WAVE)
        set_plotparams(ax, xticks=(1000, 200), yticks=None)
    legend(
        heading,
        title,
        [
            Line2D(
                [],
                [],
                color=BLUE,
                marker="o",
                mfc="white",
                ls="none",
                label="Field stars",
            ),
            Line2D([], [], color=RED, label="Moffat fit"),
            Line2D([], [], color=BLUE, ls="--", label="Perfectly centred"),
            Line2D([], [], color=RED, label="Observed peak"),
        ],
    )
