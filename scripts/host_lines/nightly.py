"""Automatic cached diagnostics from matched science products. No accepted z."""

import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from . import plots
from .alfosc import measure

if __package__ == "host_lines":
    import host_extract
else:
    from .. import host_extract


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_trace(frame):
    selected = [t for t, v in frame["traces"].items() if v["used"]] or list(
        frame["traces"]
    )
    match = frame.get("identity", {}).get("trace")
    if match and match in selected and not any(v["used"] for v in frame["traces"].values()):
        return match
    if len(selected) != 1:
        raise ValueError("No unique science trace")
    return selected[0]


def trial_settings(frame, trace):
    checks = frame.get("checks", {})
    loss = checks.get("slit_loss", {})
    if (
        loss.get("trace") == trace
        and frame["traces"][trace]["flux"]
        and all(
            loss.get(k) is not None
            for k in (
                "seeing_as",
                "airmass_mid",
                "acquisition_airmass",
                "reference_A",
                "beta",
            )
        )
    ):
        return {
            k: loss[k]
            for k in (
                "seeing_as",
                "airmass_mid",
                "acquisition_airmass",
                "reference_A",
                "beta",
            )
        }


def point_source(frame, record, folder, settings):
    """Reuse the acquisition PSF as a proxy for the width during this exposure."""
    width = (
        settings["seeing_as"]
        / record["scale_as"]
        * (settings["airmass_mid"] / settings["acquisition_airmass"]) ** 0.6
        * (6000 / settings["reference_A"]) ** -0.2
    )
    with host_extract.extract(
        frame["spec"], frame["image"], record["trace"], width, beta=settings["beta"]
    ) as product:
        product.writeto(folder / "Point.fits", checksum=True)
        title = " / ".join(
            filter(
                None,
                [record["target"], record["raw"], record["placement"], "Experimental"],
            )
        )
        plots.point_trial(product, title, folder / "Point")
        return dict(
            fwhm_px=width,
            beta=settings["beta"],
            median_chi2red=float(np.nanmedian(product["POINT"].data["chi2red"])),
        )


def save_record(folder, frame, inputs):
    r, samples = measure(frame["spec"], frame["image"], inputs["trace"])
    if r["raw"] != frame["raw"].name or r["target"] != frame["target"]:
        raise ValueError("Exposure identity mismatch")
    r.update(inputs=inputs, placement=inputs["placement"])
    if inputs["seeing"]:
        try:
            r["point"] = point_source(frame, r, folder, inputs["seeing"])
        except Exception as exc:
            r["point_error"] = str(exc)
    np.savez_compressed(folder / "profiles.npz", **samples)
    plots.save([(r, folder / "profiles.npz")], folder / "Lines")
    if any(digest(frame[k]) != inputs[k] for k in ("spec", "image")):
        raise ValueError("Science products changed during host search")
    (folder / "lines.json").write_text(json.dumps(r, allow_nan=False, indent=2))
    names = ["lines.json", "profiles.npz", "Lines.pdf", "Lines.jpg"]
    if "point" in r:
        names += ["Point.fits", "Point.pdf", "Point.jpg"]
    (folder / "hashes.json").write_text(
        json.dumps({n: digest(folder / n) for n in names})
    )


def verified(folder, inputs):
    hashes = json.loads((folder / "hashes.json").read_text())
    record = json.loads((folder / "lines.json").read_text())
    names = ["lines.json", "profiles.npz", "Lines.pdf", "Lines.jpg"]
    if "point" in record:
        names += ["Point.fits", "Point.pdf", "Point.jpg"]
    if record["inputs"] != inputs or any(
        hashes.get(n) != digest(folder / n) for n in names
    ):
        raise ValueError("Host evidence changed")
    return record


def exposure(frame, folder, code):
    trace = select_trace(frame)
    status = (frame["visit"] or {}).get("status")
    placement = (
        ""
        if status == "INSIDE"
        else ("Outside slit" if status == "OUTSIDE" else "Check slit placement")
    )
    if status=="INSIDE" and frame.get("identity",{}).get("trace",trace)!=trace:
        placement="Check trace"
    inputs = dict(
        spec=digest(frame["spec"]),
        image=digest(frame["image"]),
        trace=trace,
        placement=placement,
        seeing=trial_settings(frame, trace),
        code=code,
    )
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
    dest = folder / (frame["raw"].stem + "_" + key)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            staging = Path(temp) / "review"
            staging.mkdir()
            save_record(staging, frame, inputs)
            try:
                staging.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    r = verified(dest, inputs)
    s = r["spectral"]
    solution = s["solutions"][0] if s["z"] is not None else None
    trial = r.get("mask_trial", {}).get("spectral", {})
    info = dict(
        trace=trace,
        placement=placement,
        status=s["status"],
        z=s["z"],
        z_error=solution["z_error"] if solution else None,
        groups=solution["consistent_groups"] if solution else [],
        origin=r["origin"]["status"],
        mask_trial_z=trial.get("z"),
        accepted_redshift=None,
        evidence=str(dest / "lines.json"),
        sha256=digest(dest / "lines.json"),
    )
    frame["lines"] = dict(record=r, summary=info, folder=dest, figure=dest / "Lines")
    return info, (r, dest / "profiles.npz")


def diagnostics(frames, dest, day, issues):
    folder = dest / "host-lines"
    folder.mkdir(parents=True, exist_ok=True)
    sources = [
        *sorted(Path(__file__).parent.glob("*.py")),
        Path(host_extract.__file__),
        Path(__file__).parents[1] / "plot_style.py",
        Path(__file__).parents[1] / "trace_review" / "display.py",
    ]
    code = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    reports = {}
    items = []
    collages = []
    for name, f in frames.items():
        if f["role"] != "Science" or not (f["spec"] and f["image"]):
            continue
        try:
            reports[name], item = exposure(f, folder, code)
            items.append(item)
        except Exception as exc:
            f["line_error"] = str(exc)
            reports[name] = dict(
                status="unavailable", reason=str(exc), accepted_redshift=None
            )
            issues.append(f"{name} · Emission lines unavailable. {exc}")
    if len(items) > 1:
        for i in range(0, len(items), 4):
            chunk = items[i : i + 4]
            key = hashlib.sha256(
                " ".join(p.parent.name for _, p in chunk).encode()
            ).hexdigest()[:16]
            stem = folder / f"HostLines_{day}_{key}"
            try:
                marker = stem.with_suffix(".json")
                files = [stem.with_suffix(s) for s in (".pdf", ".jpg")]
                if not marker.exists():
                    plots.save(chunk, stem)
                    marker.write_text(json.dumps([digest(p) for p in files]))
                if [digest(p) for p in files] != json.loads(marker.read_text()):
                    raise ValueError("Saved collage changed")
                collages.append(stem)
            except Exception as exc:
                issues.append(f"Host line collage unavailable. {exc}")
    return reports, collages
