#!/usr/bin/env python
"""Run separate ALFOSC QA trials on a verified trace revision or sky capture."""

import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from scipy.signal import find_peaks

if __package__:
    from .trace_review import background, halpha
    from .capture_reduction import digest
else:
    from trace_review import background, halpha
    from capture_reduction import digest


def recover(parent, raw, positions, width):
    """Counts-only fixed detector windows, including failed reductions."""
    m = json.loads(parent.read_text())
    passes = [p for p in m["passes"] if p["raw"] == raw]
    if not passes:
        raise ValueError("No matching captured exposure")
    entry = passes[0]
    source = parent.parent / entry["file"]
    if source.parent != parent.parent or digest(source) != entry["sha256"]:
        raise ValueError("Capture changed")
    with np.load(source, allow_pickle=False) as data:
        image = data["image"]
        good = data["good"] & ~data["cosmic"] & np.isfinite(image) & (data["ivar"] > 0)
    selected = np.ma.masked_array(image, ~good)
    residual = selected - np.ma.median(selected, axis=1)[:, None]
    profile = np.ma.median(residual, axis=0).filled(np.nan)
    noise = max(1e-8, 1.4826 * np.nanmedian(abs(profile - np.nanmedian(profile))))
    peaks = find_peaks(np.nan_to_num(profile), prominence=5 * noise, distance=width)[0]
    peaks = sorted(peaks.tolist(), key=lambda i: -profile[i])[:5]
    arrays = dict(profile=profile)
    tests = []
    for i, center in enumerate(positions or peaks):
        start = int(round(center - (width - 1) / 2))
        if start < 0 or start + width > image.shape[1]:
            raise ValueError("Off-detector recovery window")
        window = slice(start, start + width)
        valid = good[:, window].all(1) & (good.sum(1) > 30)
        counts = residual[:, window].sum(1).filled(np.nan)
        arrays[f"counts{i}"] = np.where(valid, counts, np.nan)
        arrays[f"window{i}"] = image[:, window]
        arrays[f"valid{i}"] = good[:, window]
        tests.append(dict(start=start, stop=start + width, valid_rows=int(valid.sum())))
    return (
        dict(
            raw=raw,
            source=entry,
            status=m["status"],
            peaks=peaks,
            windows=tests,
            failure=m.get("failure"),
            method="Fixed detector windows minus row median. Counts only. No trace adoption.",
        ),
        arrays,
    )


def sky_spectrum(e, settings, holdout):
    """Sum a complete +/-10 px aperture with the row sky covariance."""
    model, cov, basis, _ = background.bounded(
        e, settings["bands"], settings["degree"], holdout
    )
    region = abs(e["spatial_pixel"] - e["trace"][:, None]) <= 10
    terms = region @ basis
    bgvar = np.einsum("ni,nij,nj->n", terms, cov, terms)
    pixels = np.where(region, e["rectified_sky_subtracted"] - model, 0)
    var = np.where(region, e["rectified_variance"], 0).sum(axis=1) + bgvar
    return pixels.sum(axis=1), np.sqrt(var)


def trial(parent, options):
    hashes = json.loads((parent.parent / "hashes.json").read_text())
    for name in ("trace.npz", "trace.json"):
        if digest(parent.parent / name) != hashes[name]:
            raise ValueError("Trace evidence changed")
    r = json.loads(parent.read_text())
    z = r["seed"] if options.z is None else options.z
    result = dict(
        raw=r["raw"],
        placement=r["placement"],
        seed=z,
        seed_basis=r["basis"] if options.z is None else "User supplied",
        parent_inputs=r["inputs"],
        arrays_sha256=hashes["trace.npz"],
    )
    with np.load(parent.with_suffix(".npz"), allow_pickle=False) as s:
        w = s["w"]
        tr = s["trace"]
        var = s["variance"]
        sub = s["post"]
        arrays = dict(w=w)
        if z is not None:
            local = s["lsf_values"][abs(s["lsf_wave"] - 6564.61 * (1 + z)) < 350]
            lsf = float(np.median(local)) if len(local) >= 3 else r["arc_fwhm_A"]
        if options.sky:
            e = dict(
                rectified_sky_subtracted=s["pre"],
                rectified_variance=var,
                sky=np.zeros(len(w)),
                trace=tr,
                spatial_pixel=np.arange(var.shape[1]),
            )
            neighbours = [
                (s[f"other{i}"], max(n["radius"], 1.5 * n["fwhm"]))
                for i, n in enumerate(r["neighbours"])
            ]
            result["sky"], models = background.alternatives(e, neighbours)
            arrays.update(models)
            for settings in result["sky"]:
                counts, sigma = sky_spectrum(e, settings, models["holdout"])
                arrays[settings["name"] + "_counts"] = counts
                arrays[settings["name"] + "_sigma"] = sigma
                if z is not None and options.broad:
                    settings["shape"], _ = halpha.compare(
                        w,
                        counts,
                        sigma,
                        z,
                        lsf,
                        window=options.window,
                        widths=options.broad,
                    )
        if options.offset:
            if z is None:
                raise ValueError("Nearby line windows require --z")
            result["nearby"] = []
            for j, offset in enumerate(options.offset):
                info, data = background.nearby(
                    w, sub, var, tr, offset, options.width, z
                )
                result["nearby"].append(info)
                arrays.update({f"nearby{j}_{k}": v for k, v in data.items()})
        if options.broad:
            if z is None:
                raise ValueError("Line test requires --z")
            for radius in (6, 10, 20):
                k = f"r{radius}"
                result[k], data = halpha.compare(
                    w,
                    s[k + "_counts"],
                    s[k + "_sigma"],
                    z,
                    lsf,
                    window=options.window,
                    widths=options.broad,
                    draws=200,
                )
                arrays.update({k + "_" + name: v for name, v in data.items()})
    return result, arrays


def draw_trial(plots, fig, axes, result, arrays):
    fig.suptitle(
        plots.label(
            " / ".join(
                filter(None, [result["raw"], result.get("placement"), "QA only"])
            )
        )
    )
    for i, ax in enumerate(axes[:, 0]):
        if "windows" in result:
            window = result["windows"][i]
            y = arrays[f"counts{i}"]
            ax.plot(y, color=plots.BLUE, lw=1.2, marker=".", ms=3)
            ax.set_xlim(0, len(y) - 1)
            ax.set_xlabel("Spectral row (px)")
            ax.set_title(
                f"Counts only / DET01 columns {window['start']} to {window['stop']-1}"
            )
            ticks = (250, 50)
        else:
            trial = result["nearby"][i]
            w = arrays["w"]
            mid = 6564.61 * (1 + result["seed"])
            key = f"nearby{i}_"
            use = (abs(w - mid) < 160) & arrays[key + "valid"]
            for j, color in enumerate([plots.BLUE, plots.RED]):
                y = np.where(use, arrays[key + "counts"][:, j], np.nan)
                err = np.sqrt(arrays[key + "variance"][:, j])
                name = "Trace" if not j else f"Offset {trial['offset_px']:+g} px"
                ax.plot(w, y, color=color, lw=1.5, marker=".", ms=5, label=name)
                ax.fill_between(w, y - err, y + err, color=color, alpha=0.16)
            plots.bands(ax, mid - 160, mid + 160)
            plots.styled_legend(
                ax,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=2,
                title=f"Conditional z = {result['seed']:.5f} / {trial['width_px']} px / "
                + trial.get("reason", "Observed blend EW available"),
            )
            ax.set_xlabel(plots.VAC)
            ticks = (50, 10)
        ax.set_ylabel("Summed counts")
        plots.set_plotparams(ax, xticks=ticks, yticks=None)


def preview(result, arrays, stage):
    """Render the requested offsets or counts-only recovery windows."""
    if __package__:
        from .trace_review import plots
    else:
        from trace_review import plots
    count = len(result.get("windows", result.get("nearby", [])))
    if not count:
        return {}
    fig, axes = plots.plt.subplots(
        count, 1, squeeze=False, figsize=(17, 4.6 * count + 1), layout="constrained"
    )
    try:
        draw_trial(plots, fig, axes, result, arrays)
        plots.savefig_light(fig, stage / "Trial")
        return {p.name: digest(p) for p in stage.glob("Trial.*")}
    finally:
        plots.plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path, help="trace.json or capture.json")
    parser.add_argument("destination", type=Path, help="Fresh revision directory")
    parser.add_argument("--raw", help="Raw filename for capture recovery")
    parser.add_argument(
        "--position", type=int, action="append", help="Fixed DET01 column for recovery"
    )
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument(
        "--sky",
        action="store_true",
        help="Compare bounded backgrounds on common held-out pixels",
    )
    parser.add_argument(
        "--offset",
        type=float,
        action="append",
        help="Matched aperture offset in pixels. Repeatable.",
    )
    parser.add_argument("--z", type=float, help="Conditional topocentric redshift")
    parser.add_argument(
        "--broad",
        type=float,
        action="append",
        help="Broad rest sigma in Angstrom. Repeatable.",
    )
    parser.add_argument("--window", type=float, default=235.0)
    opt = parser.parse_args()
    parent = opt.parent
    dest = opt.destination
    if dest.exists() or opt.width < 2:
        parser.error("Use a fresh destination and width >=2 pixels")
    before = digest(parent)
    if (
        parent.name == "capture.json"
        and opt.raw
        and not (opt.sky or opt.offset or opt.broad)
    ):
        result, arrays = recover(parent, opt.raw, opt.position, opt.width)
    elif (
        parent.name == "trace.json"
        and not (opt.raw or opt.position)
        and (opt.sky or opt.offset or opt.broad)
    ):
        result, arrays = trial(parent, opt)
    else:
        parser.error("Choose capture recovery or trace trials")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "trial"
        stage.mkdir()
        np.savez_compressed(stage / "samples.npz", **arrays)
        result.update(
            figures_sha256=preview(result, arrays, stage),
            parent_sha256=before,
            settings=vars(opt),
            samples_sha256=digest(stage / "samples.npz"),
            qa_only=True,
            code_sha256={
                p.name: digest(p)
                for p in (
                    Path(__file__),
                    Path(background.__file__),
                    Path(halpha.__file__),
                )
            },
        )
        (stage / "trial.json").write_text(
            json.dumps(result, indent=2, allow_nan=False, default=str)
        )
        if digest(parent) != before:
            raise ValueError("Parent changed during trial")
        stage.rename(dest)
    print(dest / "trial.json")


if __name__ == "__main__":
    main()
