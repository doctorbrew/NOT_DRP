"""Read verified telluric products offline. Report refreshes never fit spectra."""

from pathlib import Path
import hashlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from . import telluric_correction as tel
    from .nightly_qc import BLUE, RED, label
    from .plot_style import savefig_light, set_plotparams, styled_legend
else:
    import telluric_correction as tel
    from nightly_qc import BLUE, RED, label
    from plot_style import savefig_light, set_plotparams, styled_legend


def draw(fig, grid, title, arrays):
    wave, raw, corrected, transmission = arrays
    heading = fig.add_subplot(grid[0, :])
    heading.axis("off")
    full = fig.add_subplot(grid[1, :])
    trans = fig.add_subplot(grid[2, :])
    units = r"$F_\lambda$ ($10^{-17}$ cgs / \AA)"
    wavelength = r"Vacuum wavelength (\AA)"

    def spectra(ax, lo, hi, step):
        region = (wave >= lo) & (wave <= hi)
        for series, colour, name in [
            (raw, BLUE, "Original"),
            (corrected, RED, "Corrected"),
        ]:
            ax.plot(wave[region], series[region], color=colour, lw=1.6, label=name)
        ax.set_xlim(lo, hi)
        set_plotparams(ax, xticks=step, yticks=None)

    spectra(full, 6000, 9000, (500, 100))
    full.set_ylabel(units)
    trans.plot(wave, transmission, color="0.2", lw=1.8, label="Transmission")
    trans.set_xlim(6000, 9000)
    trans.set_ylim(min(0, np.nanmin(transmission)), max(1.05, np.nanmax(transmission)))
    trans.set_ylabel("Transmission")
    trans.set_xlabel(wavelength)
    set_plotparams(trans, xticks=(500, 100), yticks=(0.5, 0.1))
    styled_legend(
        heading,
        handles=[*full.lines, *trans.lines],
        title=label(title),
        title_fontsize=20,
        loc="center",
        ncol=3,
    )
    for i, (name, lo, hi) in enumerate(tel.BANDS):
        for ax in (full, trans):
            ax.axvspan(lo, hi, color="0.5", alpha=0.13)
        zoom = fig.add_subplot(grid[3, i])
        spectra(zoom, lo - 70, hi + 70, (100, 20))
        zoom.set_title(name.replace("2", r"$_2$"))
        zoom.set_xlabel(wavelength)
        if i == 0:
            zoom.set_ylabel(units)


def save(items, day, folder, kind):
    key = hashlib.sha256(Path(__file__).read_bytes())
    for title, record, _ in items:
        key.update(title.encode())
        key.update(record["sha256"]["corrected"].encode())
    stem = folder / f"{kind}_{day}_{key.hexdigest()[:16]}"
    if all(stem.with_suffix(s).is_file() for s in (".pdf", ".jpg")):
        return stem
    fig = plt.figure(figsize=(20, 11 * len(items) + 0.6), layout="constrained")
    try:
        fig.suptitle(f"NOT / ALFOSC   {day}   Telluric correction", fontsize=23)
        grid = fig.add_gridspec(len(items), 1)
        for i, (title, _, arrays) in enumerate(items):
            draw(
                fig,
                grid[i].subgridspec(4, 4, height_ratios=[1, 3, 1.8, 2.7]),
                title,
                arrays,
            )
        savefig_light(fig, stem)
    finally:
        plt.close(fig)
    return stem


def verified_exports(corrected, target, record):
    """Only show exports labelled with both hashes for this fit and its target."""
    prefix = corrected.stem + "_"
    for path in sorted(corrected.parent.glob("*.ascii")):
        if not path.stem.startswith(prefix) or not path.stem[len(prefix) :].isdigit():
            continue
        meta = {}
        with path.open() as stream:
            for line in stream:
                if not line.startswith("#"):
                    break
                key, _, value = line[1:].strip().partition("=")
                meta[key] = value
        if (
            meta.get("OBJECT") == target
            and meta.get("TEL_SHA256") == record["sha256"]["corrected"]
            and meta.get("PARENT_SHA256") == record["parent_sha256"]
        ):
            yield path


def diagnostics(panels, day, folder, issues):
    items = []
    reports = {}
    for panel in panels:
        if panel["extension"] != 1:
            continue
        parent = panel["path"]
        if not (tel.folder(parent.resolve()) / "latest.json").is_file():
            continue
        try:
            record, paths, arrays = tel.load(parent)
            qc = record["qc"]
            reports[str(parent)] = dict(
                record,
                placement_warning=panel["placement_warning"],
                export_allowed=not (panel["placement_warning"] or qc["flags"]),
            )
            if qc["flags"]:
                issues.append(
                    f"{parent.name} · Telluric review · " + ", ".join(qc["flags"])
                )
            item = (panel["title"], record, arrays)
            products = dict(qc=qc, paths=paths, exports=[], version=record["pypeit"])
            panel["tell"] = products
            if reports[str(parent)]["export_allowed"]:
                products["exports"] = list(
                    verified_exports(paths["corrected"], panel["target"], record)
                )
            items.append(item)
            products["figure"] = save([item], day, folder, "Telluric")
        except Exception as exc:
            issues.append(f"{parent.name} · Telluric correction unavailable. {exc}")
            if "tell" not in panel:
                reports[str(parent)] = {"error": str(exc), "export_allowed": False}
                panel["tell_error"] = str(exc)
    collage = None
    if len(items) > 1:
        try:
            collage = save(items, day, folder, "TelluricCollage")
        except Exception as exc:
            issues.append(f"Telluric collage unavailable. {exc}")
    return reports, collage
