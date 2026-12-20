"""Masked spectral previews for the NOT/ALFOSC nightly log."""

import hashlib
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

if __package__:
    from .plot_style import savefig_light, set_plotparams
else:
    from plot_style import savefig_light, set_plotparams


def series(path, extension):
    with fits.open(path) as hdus:
        hdu = hdus[extension]
        if extension == 1:
            keys = ("wave", "flux", "ivar", "mask")
            fluxed = hdu.header.get("FLUXED", False)
        else:
            fluxed = "OPT_FLAM" in hdu.columns.names
            key = "OPT_FLAM" if fluxed else "OPT_COUNTS"
            keys = ("OPT_WAVE", key, key + "_IVAR", "OPT_MASK")
        wave, y, ivar, mask = [np.asarray(hdu.data[k], float).ravel() for k in keys]
        ok = (
            (mask > 0)
            & (ivar > 0)
            & np.isfinite(wave + y + ivar)
            & (wave >= 4000)
            & (wave <= 9000)
        )
        if not ok.any():
            raise ValueError("No valid samples at 4000–9000 Å")
        return wave.copy(), np.where(ok, y, np.nan), fluxed


def render(panels, day, folder):
    """Reuse unchanged plots on repeated log updates."""

    def save(group, name):
        digest = hashlib.sha256(Path(__file__).read_bytes())
        for title, x, y, fluxed in group:
            digest.update(f"{title} {fluxed}".encode())
            digest.update(x.tobytes())
            digest.update(y.tobytes())
        stem = folder / (name + "_" + digest.hexdigest()[:16])
        if all(stem.with_suffix(ext).is_file() for ext in (".jpg", ".pdf")):
            return stem
        fig, axes = plt.subplots(
            len(group),
            1,
            squeeze=False,
            figsize=(14, 5 * len(group) + 0.6),
            layout="constrained",
        )
        try:
            fig.suptitle(f"NOT / ALFOSC   {day}", fontsize=23)
            for ax, (title, wave, y, fluxed) in zip(axes[:, 0], group):
                ax.plot(wave, y, color="xkcd:dodger blue", lw=1)
                ax.set_xlim(4000, 9000)
                ax.set_title(re.sub("[^a-zA-Z0-9 .+/-]", " ", title))
                ax.set_ylabel(
                    r"$F_\lambda$ ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$ \AA$^{-1}$)"
                    if fluxed
                    else "Counts"
                )
                ax.set_xlabel(r"Vacuum wavelength (\AA)")
                set_plotparams(ax, xticks=(1000, 200), yticks=None)
            savefig_light(fig, stem)
        finally:
            plt.close(fig)
        return stem

    items = []
    for panel in panels:
        try:
            item = (panel["title"], *series(panel["path"], panel["extension"]))
            panel["figure"] = save([item], "Spectrum_" + day)
            items.append(item)
        except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
            panel["error"] = str(exc)
    if items:
        return save(items, "SpectraCollage_" + day)


def image_pairs(frames, day, folder, issues):
    """Show detector images and saved sky subtraction, without rectification."""

    def save(group, name):
        digest = hashlib.sha256(Path(__file__).read_bytes())
        for frame in group:
            for path in (frame["spec"], frame["image"]):
                if path:
                    digest.update(
                        str(
                            (path, path.stat().st_size, path.stat().st_mtime_ns)
                        ).encode()
                    )
        stem = folder / (name + "_" + day + "_" + digest.hexdigest()[:16])
        if all(stem.with_suffix(ext).is_file() for ext in (".jpg", ".pdf")):
            return stem
        fig, axes = plt.subplots(
            len(group),
            2,
            figsize=(17, 4.2 * len(group) + 0.6),
            squeeze=False,
            layout="constrained",
        )
        try:
            fig.suptitle(f"NOT / ALFOSC   {day}", fontsize=23)
            for row, frame in zip(axes, group):
                with fits.open(frame["image"]) as hdus:
                    im = hdus["DET01-SCIIMG"].data.astype(float)
                    residual = im - hdus["DET01-SKYMODEL"].data
                if frame["spec"]:
                    with fits.open(frame["spec"]) as hdus:
                        for trace in frame["traces"]:
                            y = hdus[trace].data["TRACE_SPAT"].ravel()
                            if len(y) == len(im):
                                row[0].plot(
                                    y, color="xkcd:dodger blue", ls="--", lw=1.4
                                )
                for ax, array, title in zip(
                    row, (im, residual), ("With sky", "Sky subtracted")
                ):
                    lo, mid, hi = np.nanpercentile(array, [1, 50, 99.5])
                    scale = max((hi - mid) / 10, 1.0e-6)
                    ax.imshow(
                        np.arcsinh((array.T - mid) / scale),
                        aspect="auto",
                        origin="lower",
                        cmap="gray_r",
                        vmin=np.arcsinh((lo - mid) / scale),
                        vmax=np.arcsinh(10),
                    )
                    ax.set(xlim=(-0.5, len(im) - 0.5), ylim=(-0.5, im.shape[1] - 0.5))
                    ax.set_title(
                        re.sub(
                            "[^a-zA-Z0-9 .+/-]",
                            " ",
                            f"{frame['target']} / {frame['raw'].stem} / {title}",
                        )
                    )
                    ax.set_xlabel("Spectral pixel")
                    ax.set_ylabel("Spatial pixel")
                    set_plotparams(ax, xticks=(500, 100), yticks=(100, 25))
            savefig_light(fig, stem)
        finally:
            plt.close(fig)
        return stem

    available = []
    for f in frames.values():
        if f["image"]:
            try:
                f["pair"] = save([f], "Extraction")
                available.append(f)
            except (KeyError, ValueError, OSError, TypeError) as exc:
                issues.append(f"{f['image'].name} preview unavailable. {exc}")
    if available:
        return save(available, "ExtractionCollage")
