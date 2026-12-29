#!/usr/bin/env python
"""Fit a separate PypeIt PCA correction and verify its relationship to the coadd."""

import hashlib
from importlib.metadata import version
import json
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

import click
import numpy as np
from astropy.io import fits

if __package__:
    from .nightly_hook import logged
    from .spectrum_inputs import coadd_inputs
else:
    from nightly_hook import logged
    from spectrum_inputs import coadd_inputs

CONFIG = Path(__file__).resolve().parents[1] / "telluric_ALFOSC.par"
BANDS = (
    ("O2 B", 6860, 6950),
    ("H2O", 7150, 7350),
    ("O2 A", 7580, 7710),
    ("H2O", 8120, 8380),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def folder(parent):
    return parent.parent / "telluric" / parent.name


def files(parent, run):
    return dict(
        corrected=run / (parent.stem + "_tellcorr.fits"),
        native=run / "pypeit_raw.fits",
        model=run / (parent.stem + "_tellmodel.fits"),
        parameters=run / "telluric.par",
        config=run / CONFIG.name,
        log=run / "fit.log",
    )


def publish(root, record):
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
        json.dump(record, f, indent=2, allow_nan=False)
    Path(f.name).replace(root / "latest.json")


def require_coadd(parent):
    with fits.open(parent) as hd:
        if (
            parent.suffix != ".fits"
            or len(hd) != 2
            or hd[0].header.get("QAONLY")
            or hd[0].header.get("PYP_SPEC") != "not_alfosc"
            or hd[1].header.get("DMODCLS") != "OneSpec"
            or not hd[1].header.get("FLUXED")
            or "telluric" in hd[1].columns.names
        ):
            raise ValueError("Expected an uncorrected, flux-calibrated ALFOSC OneSpec")
        coadd_inputs(hd[0].header.get("HISTORY", []))


def fit_settings(paths):
    """Check PypeIt's resolved settings before labelling a fit in the report."""
    settings = {}
    for line in paths["parameters"].read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep:
            settings[key.strip()] = value.strip()
    if (
        settings.get("teltype") != "pca"
        or settings.get("objmodel") != "poly"
        or settings.get("polyorder") != "3"
    ):
        raise ValueError("Expected PCA tellurics and a third-order continuum")
    if [float(x) for x in settings["fit_wv_min_max"].rstrip(",").split(",")] != [
        6000,
        9000,
    ]:
        raise ValueError("Expected the ALFOSC fit interval 6000–9000 Å")
    return settings


def bounded_product(parent, paths):
    """Keep the original pixels outside the fit, including masks and variance."""
    fit_settings(paths)
    paths["corrected"].rename(paths["native"])
    with fits.open(parent) as src, fits.open(paths["native"]) as hd:
        original = src[1].data
        original = original[original["wave"] > 1]
        child = hd[1].data
        wave = child["wave"]
        if not np.array_equal(wave, original["wave"]):
            raise ValueError("Changed wavelength grid")
        outside = (wave < 6000) | (wave > 9000)
        for key in ("flux", "ivar", "mask"):
            child[key][outside] = original[key][outside]
        child["sigma"][outside] = 0
        keep = outside & (original["ivar"] > 0)
        child["sigma"][keep] = 1 / np.sqrt(original["ivar"][keep])
        child["telluric"][outside] = 1
        child["obj_model"][outside] = np.nan
        child["mask"][original["mask"] != 1] = 0
        hd[0].header["TELSHA"] = digest(parent)
        hd[0].header["TELMIN"] = 6000.0
        hd[0].header["TELMAX"] = 9000.0
        hd[0].header.add_history(
            "NOT_DRP: telluric correction only from 6000 to 9000 Angstrom"
        )
        hd.writeto(paths["corrected"], checksum=True)


def fit(parent, maxiter=None):
    """Use a private working directory because tellfit writes fixed basenames."""
    parent = Path(parent).resolve()
    require_coadd(parent)
    root = folder(parent)
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="fit-", dir=root))
    paths = files(parent, run)
    record = dict(parent=parent.name, parent_sha256=digest(parent), run=run.name)
    try:
        record["pypeit"] = version("pypeit")
        shutil.copyfile(CONFIG, paths["config"])
        if maxiter is not None:
            config, count = re.subn(
                r"^maxiter\s*=.*$",
                f"maxiter = {maxiter}",
                CONFIG.read_text(),
                flags=re.M,
            )
            if count != 1 or maxiter < 1:
                raise ValueError("Invalid telluric rejection limit")
            paths["config"].write_text(config)
        with paths["log"].open("w") as log:
            subprocess.run(
                ["pypeit_tellfit", str(parent), "-t", CONFIG.name],
                cwd=run,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if digest(parent) != record["parent_sha256"]:
            raise ValueError("Coadd changed during telluric fit")
        bounded_product(parent, paths)
        record["sha256"] = {key: digest(path) for key, path in paths.items()}
        record["qc"], _ = assess(parent, paths)
    except Exception as exc:
        record["error"] = str(exc)
        publish(root, record)
        raise
    publish(root, record)
    return record


def band_check(wave, raw, corrected, valid, lo, hi):
    """Compare the same pixels against one local continuum from the original."""
    left = valid & (wave >= lo - 90) & (wave <= lo - 20)
    right = valid & (wave >= hi + 20) & (wave <= hi + 90)
    core = valid & (wave >= lo) & (wave <= hi)
    if min(left.sum(), right.sum()) < 5 or core.sum() < 8:
        return None
    x = wave[core]
    if np.diff(np.r_[lo, x, hi]).max() > 0.25 * (hi - lo):
        return None
    edges = [left, right]
    continuum = np.interp(
        x, [np.median(wave[b]) for b in edges], [np.median(raw[b]) for b in edges]
    )
    if not np.all(continuum > 0):
        return None
    return [float(np.median(np.abs(f[core] / continuum - 1))) for f in (raw, corrected)]


def assess(parent, paths):
    with fits.open(parent) as src, fits.open(paths["corrected"]) as out, fits.open(
        paths["model"]
    ) as model:
        data = src[1].data
        data = data[data["wave"] > 1]
        child = out[1].data
        row = model["MODEL"].data[0]
        wave, raw, t = (
            data["wave"].copy(),
            data["flux"].copy(),
            child["telluric"].copy(),
        )
        flux = child["flux"].copy()
        real = row["WAVE"] > 1
        region = (wave >= 6000) & (wave <= 9000)
        if (
            out[0].header["TELSHA"] != digest(parent)
            or any(
                src[0].header[k] != out[0].header[k]
                for k in ("TARGET", "MJD", "DISPNAME", "DECKER")
            )
            or not np.array_equal(wave, child["wave"])
            or not np.array_equal(wave, row["WAVE"][real])
            or not np.allclose(t[region], row["TELLURIC"][real][region])
            or np.any(t[~region] != 1)
            or np.any((child["mask"] == 1) & (data["mask"] != 1))
        ):
            raise ValueError("Telluric fit does not match coadd or model")
        good = (
            (data["mask"] == 1)
            & (data["ivar"] > 0)
            & np.isfinite(data["ivar"])
            & np.isfinite(raw)
        )
        if np.any(~np.isfinite(wave)) or np.any(np.diff(wave) <= 0):
            raise ValueError("Invalid telluric wavelength grid")
        valid = (child["mask"] == 1) & good & np.isfinite(t) & (t > 0)
        if (
            not valid.any()
            or not np.allclose(
                flux[valid] * t[valid], raw[valid], rtol=1e-6, atol=1e-12
            )
            or not np.allclose(
                child["ivar"][valid],
                data["ivar"][valid] * t[valid] ** 2,
                rtol=1e-6,
                atol=1e-12,
            )
        ):
            raise ValueError(
                "Telluric flux or inverse variance inconsistent with parent"
            )
        success = bool(row["SUCCESS"])
        resolution = float(row["TELL_RESLN"])
    flags = []
    if not success:
        flags.append("Optimizer did not converge")
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Invalid telluric resolving power")
    log = paths["log"].read_text(errors="replace")
    initial, separator, final = log.partition("Fitting object + telluric model")
    limit = "reached in robust_optimize"
    initial_limit = bool(separator and limit in initial)
    if limit in (final if separator else log):
        flags.append("Rejection iteration limit")
    use = valid & region
    if not use.any():
        raise ValueError("No valid fit pixels")
    if np.any(good & region & ~valid):
        flags.append("Lost valid pixels")
    if t[use].min() < 0.25 or t[use].max() > 1.05:
        flags.append("Extreme transmission")
    oxygen = use & (wave >= 7580) & (wave <= 7710)
    if oxygen.any() and t[oxygen].min() > 0.95:
        flags.append("Weak O2 A model")
    bands = []
    for name, lo, hi in BANDS:
        residuals = band_check(wave, raw, flux, use, lo, hi)
        label = f"{name} {lo}–{hi} Å"
        if residuals is None:
            flags.append(label + " unavailable")
        elif residuals[1] > 0.15 or residuals[1] > residuals[0] + 0.03:
            flags.append(label + " residual")
        bands.append(dict(label=label, residuals=residuals))
    qc = dict(
        flags=flags,
        bands=bands,
        success=success,
        initial_limit=initial_limit,
        maxiter=int(fit_settings(paths)["maxiter"]),
        resolution=resolution,
        min_transmission=float(t[use].min()),
        max_noise_gain=float(1/t[use].min()),
        masked_by_fit=int((good & region & ~valid).sum()),
    )
    return qc, (
        wave,
        np.where(good, raw, np.nan),
        np.where(use, flux, np.nan),
        np.where(use, t, np.nan),
    )


def load(parent):
    parent = Path(parent).resolve()
    root = folder(parent)
    record = json.loads((root / "latest.json").read_text())
    name = record["run"]
    if (
        not name.startswith("fit-")
        or Path(name).name != name
        or record["parent"] != parent.name
        or digest(parent) != record["parent_sha256"]
    ):
        raise ValueError("Stale telluric correction")
    if "error" in record:
        raise ValueError("Telluric fit failed. " + record["error"])
    paths = files(parent, root / name)
    for key, path in paths.items():
        if digest(path) != record["sha256"][key]:
            raise ValueError(f"Changed telluric {key}")
    qc, arrays = assess(parent, paths)
    record["qc"] = qc
    return record, paths, arrays


def export_product(parent):
    try:
        record, paths, _ = load(parent)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise click.ClickException(f"No verified telluric correction. {exc}") from exc
    if record["qc"]["flags"]:
        raise click.ClickException(
            "Telluric export withheld. " + ", ".join(record["qc"]["flags"])
        )
    return paths["corrected"]


def check_placement(raw, inputs):
    """Recheck the acquisition evidence for exactly the contributing frames."""
    if __package__:
        from . import nightly_log
    else:
        import nightly_log
    issues = []
    frames, _, _ = nightly_log.inventory(raw, issues)
    runs = raw.parent.parent / "QA" / "acquisition" / raw.name
    nightly_log.acquisition(raw, max(runs.glob("run-*"), default=None), frames, issues)
    for name in inputs:
        row = frames.get(name)
        if not row or (row["visit"] or {}).get("status") != "INSIDE":
            raise click.ClickException(
                f"Telluric export withheld. {name} lacks confirmed in-slit placement."
            )


@click.command()
@click.argument("coadd", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--maxiter",
    type=click.IntRange(min=1),
    help="Override the PCA rejection cycle limit for this fit.",
)
@click.option("--day", help="Refresh this observing night (YYYY-MM-DD) after fitting.")
@logged("Telluric correction", "day")
def main(coadd, maxiter, day):
    """Fit a saved flux-calibrated OneSpec without repeating coaddition."""
    record = fit(coadd, maxiter=maxiter)
    click.echo(folder(coadd) / record["run"])
    click.echo(json.dumps(record["qc"], indent=2))


if __name__ == "__main__":
    main()
