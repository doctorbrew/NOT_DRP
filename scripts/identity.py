"""Reconcile the requested sky position, admitted peak and extracted trace."""

from pathlib import Path
import hashlib
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

if __package__:
    from .slit_losses import observed_core
else:
    from slit_losses import observed_core


def identify(frame):
    visit = frame.get("visit") or {}
    status = visit.get("status", "UNAVAILABLE")
    result = dict(
        placement=status,
        verdict="Outside slit" if status == "OUTSIDE" else "Check placement",
        trace=None,
    )
    if status != "INSIDE":
        return result
    try:
        path = next(p for p in visit["files"] if p.name == visit["stem"] + "_slit.fits")
        slit, sh = fits.getdata(path, header=True)
        im, oh = fits.getdata(path.with_name(visit["stem"] + "_open.fits"), header=True)
        h = fits.getheader(frame["raw"])
        if (
            sh["FILENAME"] != visit["slit"]
            or oh["FILENAME"] != visit["open"]
            or sh["DETWIN1"] != oh["DETWIN1"]
            or sh["DETXBIN"] != 1
            or h["OBJECT"] != visit["target"]
        ):
            raise ValueError("Acquisition mismatch")
        sky = WCS(sh).celestial
        ra, dec = [visit.get("median_" + k, visit[k]) for k in ("ra_deg", "dec_deg")]
        target = float(sky.all_world2pix([[ra, dec]], 0)[0, 0])
        peak = observed_core(im, slit, visit)["slit_x"]

        def start(header):
            return int(header["DETWIN1"].split(":")[0].strip("[ "))

        def project(x):
            return float((start(sh) + x - start(h) + 0.5) / h["DETXBIN"] - 0.5)

        scale = visit["scale_as_pix"] * h["DETXBIN"]
        expected, admitted = project(target), project(peak)
        offsets = {
            t: float((v["pos"] - expected) * scale)
            for t, v in frame["traces"].items()
            if v["pos"] is not None
        }
        matches = [t for t, d in offsets.items() if abs(d) < 0.8]
        peaks = [
            t
            for t in offsets
            if abs(frame["traces"][t]["pos"] - admitted) * scale < 0.8
        ]
        east, north = sky.pixel_scale_matrix[:, 0]
        result.update(
            expected_px=expected,
            peak_px=admitted,
            offsets_as=offsets,
            registration_rms_as=visit.get("gaia_radial_rms_as"),
            pa_deg=float(np.degrees(np.arctan2(east, north)) % 360),
            verdict=(
                "Multiple plausible traces"
                if max(len(matches), len(peaks)) > 1
                else "Check trace"
            ),
        )
        if (
            matches == peaks
            and len(matches) == 1
            and abs(target - peak) * visit["scale_as_pix"] < 0.8
            and visit.get("gaia_radial_rms_as", 1) < 0.25
        ):
            result.update(trace=matches[0], verdict="Target trace matched")
    except (StopIteration, ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        result.update(verdict="Check trace", reason=str(exc) or "Missing registration")
    return result


def export_metadata(raw, inputs, path):
    if __package__:
        from . import nightly_log
    else:
        import nightly_log
    raw = Path(raw).absolute()
    root = raw.parent.parent
    issues = []
    frames, _, _ = nightly_log.inventory(raw, issues)
    runs = root / "QA" / "acquisition" / raw.name
    run = max(runs.glob("run-*"), default=None)
    nightly_log.acquisition(raw, run, frames, issues)
    nightly_log.extractions(root, raw.name, frames, issues)
    status = []
    out = {"SPEC_SHA256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    for i, (name, (parent, extension, trace)) in enumerate(inputs.items()):
        frame = frames.get(name, {})
        result = identify(frame)
        status.append(result["placement"])
        out[f"RAW_SHA256_{i}"] = hashlib.sha256((raw / name).read_bytes()).hexdigest()
        if parent.get("DRPSHA"):
            out[f"SENS_SHA256_{i}"] = parent["DRPSHA"]
        if status[-1] == "INSIDE" and (
            result["trace"] != trace
            or extension.get("SPAT_PIXPOS") != frame["traces"][trace]["pos"]
        ):
            status[-1] = "REVIEW"
        out[f"PLACEMENT_{i}"] = name + " " + trace + " " + status[-1]
    out["PLACEMENT"] = status[0] if len(set(status)) == 1 else "MIXED"
    out["UPLOAD"] = {"INSIDE": "MATCHED", "OUTSIDE": "BLOCKED", "MIXED": "BLOCKED"}.get(
        out["PLACEMENT"], "REVIEW"
    )
    if run and (run / "report.json").is_file():
        out["ACQ_SHA256"] = hashlib.sha256(
            (run / "report.json").read_bytes()
        ).hexdigest()
    return out
