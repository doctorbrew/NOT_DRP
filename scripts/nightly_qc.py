"""NOT/ALFOSC nightly diagnostics drawn directly from verified FITS products."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from astropy.io import fits

if __package__:
    from .plot_style import savefig_light, set_plotparams, styled_legend
else:
    from plot_style import savefig_light, set_plotparams, styled_legend

BLUE = "xkcd:dodger blue"
RED = "xkcd:red"
BANDS = ((4000, 5500), (5500, 7000), (7000, 9000))


def label(text):
    return re.sub("[^a-zA-Z0-9 .+/-]", " ", text)


@dataclass
class Profile:
    observed: np.ndarray
    sky: np.ndarray
    apertures: dict


def spatial_bands(image, sky, wave, good, traces):
    """Average identical detector pixels for data and sky, without resampling."""
    if image.ndim != 2 or any(a.shape != image.shape for a in (sky, wave, good)):
        raise ValueError("Inconsistent detector image dimensions")
    valid = good & np.isfinite(image) & np.isfinite(sky) & np.isfinite(wave)
    x = np.arange(image.shape[1])
    bands = []
    for lo, hi in BANDS:
        use = valid & (wave >= lo) & (wave < hi)
        count = use.sum(axis=0)
        denom = np.where(count, count, np.nan)
        observed, model = [
            np.sum(a, axis=0, where=use, dtype=float) / denom for a in (image, sky)
        ]
        apertures = {}
        for name, (trace, radius) in traces.items():
            # Geometry is independent of the bad-pixel mask. Use the rows
            # crossing the trace, so tilted wavelength maps do not shift it.
            rows = np.flatnonzero(np.isfinite(trace) & (trace >= 0) & (trace <= x[-1]))
            wavelengths = wave[rows, np.rint(trace[rows]).astype(int)]
            centres = trace[rows[(wavelengths >= lo) & (wavelengths < hi)]]
            if not centres.size:
                continue
            fraction = None
            if radius is not None:
                left = np.maximum(x - 0.5, centres[:, None] - radius)
                right = np.minimum(x + 0.5, centres[:, None] + radius)
                fraction = np.maximum(right - left, 0).mean(axis=0)
            apertures[name] = (float(np.median(centres)), fraction)
        bands.append(Profile(observed, model, apertures))
    if not any(np.isfinite(b.observed).any() for b in bands):
        raise ValueError("No unmasked spatial data in the inspection window")
    return bands


def read_profiles(frame, issues):
    with fits.open(frame["image"]) as hdus:
        image, sky, wave, mask, ivar = [
            hdus["DET01-" + key].data
            for key in ("SCIIMG", "SKYMODEL", "WAVEIMG", "BPMMASK", "IVARRAW")
        ]
        if mask.shape != image.shape or ivar.shape != image.shape:
            raise ValueError("Inconsistent mask or variance dimensions")
        good = (mask == 0) & np.isfinite(ivar) & (ivar > 0)
        traces = {}
        if frame["spec"]:
            with fits.open(frame["spec"]) as spec:
                for name in frame["traces"]:
                    try:
                        obj = spec[name]
                        trace = obj.data["TRACE_SPAT"].ravel()
                        if len(trace) != len(image) or (
                            "trace_spec" in [n.lower() for n in obj.columns.names]
                            and not np.array_equal(
                                obj.data["trace_spec"].ravel(), np.arange(len(image))
                            )
                        ):
                            raise ValueError("Trace rows do not match the detector")
                        radius = obj.header.get(
                            "BOX_R_PIX", obj.header.get("BOX_RADIUS")
                        )
                        if (
                            not isinstance(radius, (int, float))
                            or not 0 < radius < image.shape[1] / 2
                        ):
                            issues.append(
                                f"{frame['raw'].name} · {name} · Boxcar radius unavailable."
                            )
                            radius = None
                        traces[name] = trace, radius
                    except (KeyError, TypeError, ValueError) as exc:
                        issues.append(
                            f"{frame['raw'].name} · {name} · Trace overlay unavailable. {exc}"
                        )
        bands = spatial_bands(image, sky, wave, good, traces)
    for name in traces:
        if not all(name in b.apertures for b in bands):
            issues.append(
                f"{frame['raw'].name} · {name} · Incomplete trace wavelength coverage."
            )
    return bands, list(traces)


def draw_profiles(axes, heading, title, payload):
    bands, names = payload
    for col, ((lo, hi), band) in enumerate(zip(BANDS, bands)):
        x = np.arange(len(band.observed))
        ax = axes[0, col]
        ax.plot(x, band.observed, color="0.2", lw=1.3)
        ax.plot(x, band.sky, color=BLUE, lw=2, ls="--")
        for centre, _ in band.apertures.values():
            ax.axvline(centre, color=RED, lw=1.4, ls=":")
        ax.set_xlim(0, x[-1])
        ax.set_title(rf"{lo}--{hi} \,\AA")
        if not col:
            ax.set_ylabel("Mean counts")
        set_plotparams(ax, xticks=(100, 25), yticks=None)
        for row, name in enumerate(names, 1):
            ax = axes[row, col]
            if col == 1:
                ax.set_title(label(name), fontsize=18)
            if name not in band.apertures:
                ax.set_axis_off()
                ax.text(
                    0.5, 0.5, "No trace coverage", transform=ax.transAxes, ha="center"
                )
                continue
            centre, fraction = band.apertures[name]
            select = abs(x - centre) <= 45
            if fraction is not None:
                ax.bar(
                    x[select],
                    np.ones(select.sum()),
                    width=1,
                    transform=ax.get_xaxis_transform(),
                    color=[
                        (*matplotlib.colors.to_rgb(RED), 0.17 * f)
                        for f in fraction[select]
                    ],
                    linewidth=0,
                )
            ax.axhline(0, lw=1, color="0.55", ls=":")
            ax.axvline(centre, color=RED, lw=1.6, ls="--")
            residual = (band.observed - band.sky)[select]
            ax.plot(x[select], residual, color=BLUE, lw=1.8)
            ax.set_xlim(x[select][0], x[select][-1])
            if not col:
                ax.set_ylabel("Sky-subtracted\ncounts")
            if not np.isfinite(residual).any():
                ax.text(
                    0.5, 0.7, "No valid pixels", transform=ax.transAxes, ha="center"
                )
            set_plotparams(ax, xticks=(20, 5), yticks=None)
        axes[-1, col].set_xlabel("Spatial pixel")
    handles = [
        Line2D([], [], color="0.2", label="Observed"),
        Line2D([], [], color=BLUE, ls="--", label="Sky model"),
    ]
    if names:
        handles.extend(
            [
                Line2D([], [], color=BLUE, label="Observed minus sky"),
                Line2D([], [], color=RED, ls="--", label="Trace centre"),
            ]
        )
        if any(f is not None for b in bands for _, f in b.apertures.values()):
            handles.append(Patch(color=RED, alpha=0.17, label="Boxcar aperture"))
    styled_legend(
        heading,
        handles=handles,
        loc="center",
        ncol=len(handles),
        title=label(title),
        title_fontsize=20,
    )


def response_curves(path):
    """Read the measured zeropoint, response, throughput and calibrated standard."""
    with fits.open(path) as hdus:
        table = hdus["SENS"].data
        if len(table) != 1:
            raise ValueError("Expected a single ALFOSC response")
        row = table[0]

        def curve(wave, y, mask):
            wave, y, mask = [np.asarray(a).squeeze() for a in (wave, y, mask)]
            if wave.ndim != 1 or y.shape != wave.shape or mask.shape != wave.shape:
                raise ValueError("Inconsistent calibration grids")
            ok = (
                mask.astype(bool)
                & np.isfinite(wave)
                & np.isfinite(y)
                & (wave >= 4000)
                & (wave <= 9000)
            )
            if not ok.any():
                raise ValueError(
                    "No valid calibration samples in the inspection window"
                )
            return wave.copy(), np.where(ok, y, np.nan)

        grid = hdus["WAVE"].data
        through = hdus["THROUGHPUT"].data
        ivar = row["SENS_FLUXED_STD_FLAM_IVAR"]
        curves = (
            curve(row["SENS_WAVE"], row["SENS_ZEROPOINT"], row["SENS_ZEROPOINT_GPM"]),
            curve(grid, hdus["ZEROPOINT"].data, hdus["ZEROPOINT"].data > 0),
            curve(grid, through * 100, through >= 0),
            curve(
                row["SENS_FLUXED_STD_WAVE"],
                row["SENS_FLUXED_STD_FLAM"],
                row["SENS_FLUXED_STD_MASK"].astype(bool)
                & np.isfinite(ivar)
                & (ivar > 0),
            ),
        )

        if "SENS_STD_MODEL_FLAM" in table.names:
            model = row["SENS_STD_MODEL_FLAM"]
            curves += (curve(row["SENS_FLUXED_STD_WAVE"], model, model > 0),)
        return curves


def draw_response(axes, heading, title, curves):
    a, b, c = axes[0]
    a.plot(*curves[0], color="0.35", lw=1.1, label="Measured")
    a.plot(*curves[1], color=RED, lw=2, label="Response")
    b.plot(*curves[2], color=BLUE)
    c.plot(
        curves[3][0],
        curves[3][1] / 1e5,
        color=BLUE,
        lw=1.4,
        label="Calibrated standard",
    )
    if len(curves) > 4:
        c.plot(
            curves[4][0],
            curves[4][1] / 1e5,
            color=RED,
            ls="--",
            lw=1.4,
            label="Reference model",
        )
    a.set_ylabel("Zeropoint (mag)")
    b.set_ylabel(r"Throughput (\%)")
    c.set_ylabel(r"$F_\lambda$ ($10^{-12}$ cgs / \AA)")
    styled_legend(
        heading,
        handles=[*a.lines, *c.lines],
        loc="center",
        ncol=4,
        title=label(title),
        title_fontsize=20,
    )
    for ax in axes[0]:
        ax.set_xlim(4000, 9000)
        ax.set_xlabel(r"Vacuum wavelength (\AA)")
        set_plotparams(ax, xticks=(2000, 500), yticks=None)


@dataclass
class Diagnostic:
    title: str
    inputs: tuple
    draw: object
    payload: tuple
    rows: int


def save(group, name, day, folder):
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(__file__).with_name("plot_style.py").read_bytes())
    for item in group:
        digest.update(item.title.encode())
        for path in item.inputs:
            if path:
                digest.update(
                    str((path, path.stat().st_size, path.stat().st_mtime_ns)).encode()
                )
    stem = folder / f"{name}_{day}_{digest.hexdigest()[:16]}"
    if all(stem.with_suffix(ext).is_file() for ext in (".pdf", ".jpg")):
        return stem
    heights = []
    for item in group:
        heights.extend([0.85] + [2.8] * item.rows)
    fig = plt.figure(
        figsize=(19, 3.35 * sum(d.rows for d in group) + 1.1 * len(group) + 0.6),
        layout="constrained",
    )
    grid = fig.add_gridspec(len(heights), 3, height_ratios=heights)
    try:
        fig.suptitle(f"NOT / ALFOSC   {day}", fontsize=23)
        i = 0
        for item in group:
            heading = fig.add_subplot(grid[i, :])
            heading.set_axis_off()
            i += 1
            axes = np.array(
                [
                    [fig.add_subplot(grid[r, c]) for c in range(3)]
                    for r in range(i, i + item.rows)
                ]
            )
            item.draw(axes, heading, item.title, item.payload)
            i += item.rows
        savefig_light(fig, stem)
    finally:
        plt.close(fig)
    return stem


def diagnostics(frames, responses, day, folder, issues):
    group = []
    for frame in frames.values():
        if not frame["image"]:
            continue
        try:
            payload = read_profiles(frame, issues)
            title = f"{frame['target']} / {frame['raw'].stem}"
            if frame["role"] == "Science":
                status = (frame["visit"] or {}).get("status")
                if status != "INSIDE":
                    title += (
                        " / Target outside slit"
                        if status == "OUTSIDE"
                        else " / Check slit placement"
                    )
            item = Diagnostic(
                title,
                (frame["image"], frame["spec"]),
                draw_profiles,
                payload,
                1 + len(payload[1]),
            )
            frame["profile"] = save([item], "SpatialProfile", day, folder)
            group.append(item)
        except (KeyError, ValueError, OSError, TypeError, IndexError) as exc:
            issues.append(f"{frame['raw'].name} · Spatial profile unavailable. {exc}")
    for response in responses:
        path = response["path"]
        try:
            item = Diagnostic(
                f"{response['target']} / {path.name}",
                (path,),
                draw_response,
                response_curves(path),
                1,
            )
            response["figure"] = save([item], "Response", day, folder)
            group.append(item)
        except (KeyError, ValueError, OSError, TypeError, IndexError) as exc:
            issues.append(f"{path.name} · Response preview unavailable. {exc}")
    if group:
        return save(group, "QCCollage", day, folder)
