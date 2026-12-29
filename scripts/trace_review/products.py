"""Non-destructive per-exposure science spectra from the registered spatial fit."""

from pathlib import Path
import hashlib
import json
import tempfile

import numpy as np
from astropy.io import fits
from astropy.table import Table

from . import companion
from .analysis import digest


def correct(wave, flux, error, systematic, model):
    """Apply absolute model transmission at observed wavelengths without extrapolation."""

    def sample(key):
        return np.interp(wave, model["wave_A"], model[key], left=np.nan, right=np.nan)

    t = sample("transmission")
    dt = sample("transmission_spread")
    valid = (t >= 0.2) & (t <= 1) & (dt >= 0) & (dt < 0.5 * t)
    t = np.where(valid, t, np.nan)
    return flux / t, error / t, np.hypot(systematic / t, flux * dt / t**2), t


def extract(r, samples, spec, model=None):
    """Calibrate the simultaneous PSF coefficient on its native, masked rows."""
    wave = samples["w"] * r["velocity_factor"]
    start = r["first_row"]
    with fits.open(spec) as hd:
        obj = hd[r["trace"]]
        d = obj.data[start : start + len(wave)]
        native, scale = companion.response(d)
        good = (
            samples["point_supported"]
            & np.isfinite(scale)
            & (abs(native - wave) < 1)
            & d["OPT_MASK"].astype(bool)
            & (d["OPT_FLAM_IVAR"] > 0)
        )
        original = np.where(d["OPT_MASK"].astype(bool), d["OPT_FLAM"], np.nan)
    y, err, sys = (
        samples[key] * scale
        for key in ("point_counts", "point_error", "point_systematic")
    )
    t = np.ones_like(y)
    if model is not None:
        if model.get("trace") != r["trace"] or model.get("status") != "INSIDE":
            raise ValueError("No matching slit model")
        y, err, sys, t = correct(samples["w"], y, err, sys, model)
    good &= np.isfinite(y + err + sys) & (err > 0)
    if good.sum() < 100 or good.mean() < 0.5:
        raise ValueError("Insufficient supported wavelength coverage")
    table = Table(
        dict(
            WAVE=wave,
            FLUX=np.where(good, y, np.nan),
            ERROR=np.where(good, err, np.nan),
            MODEL_SPREAD=np.where(good, sys, np.nan),
            VALID=good,
            TRANSMISSION=t,
            ORIGINAL_OPT=original,
        )
    )
    table["WAVE"].unit = "Angstrom"
    for col in ("FLUX", "ERROR", "MODEL_SPREAD", "ORIGINAL_OPT"):
        table[col].unit = "1e-17 erg / (s cm2 Angstrom)"
    return table


def publish(frame, absolute=False):
    review = frame["trace_review"]
    r = review["record"]
    identity = frame["identity"]
    if (
        r["placement"]
        or identity["placement"] != "INSIDE"
        or identity["trace"] != r["trace"]
    ):
        return dict(
            reason=(
                "Outside slit"
                if identity["placement"] == "OUTSIDE"
                else "Trace or placement unverified"
            )
        )
    if not r["components"].get("rows"):
        return dict(reason=r["components"]["reason"])
    if not r.get("seeing_px") or not r["contrast"]["accepted"]:
        return dict(reason="Need acquisition PSF and spatially distinct source")
    for k in ("spec", "image", "raw"):
        if digest(frame[k]) != r["inputs"][k]:
            raise ValueError("Changed reduction input")
    dest = review["folder"]
    hashes = json.loads((dest / "hashes.json").read_text())
    for name in ("trace.json", "trace.npz"):
        if digest(dest / name) != hashes[name]:
            raise ValueError("Changed spatial fit")
    model = frame["checks"].get("slit_loss")
    if not model or model["trace"] != r["trace"] or model["status"] != "INSIDE":
        return dict(reason="No matched PSF")
    result = dict(absolute_requested=absolute)
    for apply in ([False, True] if absolute else [False]):
        key = "slit_corrected" if apply else "host_subtracted"
        try:
            with np.load(dest / "trace.npz", allow_pickle=False) as data:
                table = extract(r, data, frame["spec"], model if apply else None)
            h = fits.Header()
            h.update(
                FILENAME=r["raw"],
                OBJECT=r["target"],
                TRACEID=r["trace"],
                SHA1D=r["inputs"]["spec"],
                SHA2D=r["inputs"]["image"],
                RAW_SHA=r["inputs"]["raw"],
                MODELSHA=digest(dest / "trace.json"),
                HOSTSUB=True,
                SLITCOR=apply,
                PLACEMNT="INSIDE",
                WAVEFRM=r["velocity_type"],
                VACUUM=True,
                EXPTIME=fits.getheader(frame["raw"])["EXPTIME"],
            )
            h.add_history(
                "PSF counts with extended component and residual sky fitted jointly."
            )
            h.add_history(
                "ERROR conditional diagonal. MODEL_SPREAD is sensitivity, not sigma."
            )
            provenance = json.dumps(
                dict(
                    identity=identity,
                    components=r["components"],
                    response=frame.get("response_audit"),
                    model=model,
                    inputs=r["inputs"],
                ),
                sort_keys=True,
            )
            stamp = hashlib.sha256(
                (provenance + digest(dest / "trace.json")).encode()
            ).hexdigest()[:12]
            path = dest / (key + "_" + stamp + ".fits")
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                fits.HDUList(
                    [
                        fits.PrimaryHDU(header=h),
                        fits.BinTableHDU(table, name="SPECTRUM"),
                        fits.ImageHDU(
                            np.frombuffer(provenance.encode(), dtype="u1"),
                            name="METADATA",
                        ),
                    ]
                ).writeto(Path(tmp) / path.name, checksum=True)
                (Path(tmp) / path.name).replace(path)
            result[key] = dict(
                path=str(path),
                sha256=digest(path),
                valid=int(table["VALID"].sum()),
                rows=len(table),
            )
        except (ValueError, KeyError) as exc:
            result[key + "_error"] = str(exc)
            if not apply:
                break
    return result
