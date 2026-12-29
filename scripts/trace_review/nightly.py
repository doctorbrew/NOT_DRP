"""Version and verify the trace review independently from the host search."""

import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from . import analysis, plots, calibration, contamination
from .analysis import digest


def inputs_for(frame, frames, root, code):
    host = frame["lines"]["record"]
    inputs = {k: digest(frame[k]) for k in ("raw", "image", "spec")}
    if any(inputs[k] != host["inputs"][k] for k in ("image", "spec")):
        raise ValueError("Host parent changed")
    inputs.update(host=frame["lines"]["summary"]["sha256"], code=code)
    proxy = frame.get("checks", {}).get("wide_seeing")
    if proxy and not host["placement"] and "point" not in host:
        inputs["wide_seeing"] = dict(
            filename=proxy["filename"],
            stars=len(proxy["stars"]),
            sampling_px=proxy["sampling_px"],
            beta=proxy["beta"],
            fwhm_px=proxy["seeing_as"]
            / host["scale_as"]
            * (frame["airmass"] / proxy["airmass"]) ** 0.6,
        )
    try:
        arc = calibration.arc_path(root, frame["image"])
    except (ValueError, KeyError):
        arc = Path("missing")
    if arc.is_file():
        inputs["arc"] = digest(arc)
    evidence = frame["image"].parent / "reduction-evidence" / "capture.json"
    if evidence.exists():
        inputs["capture"] = digest(evidence)
        for p in json.loads(evidence.read_text())["passes"]:
            if (
                p["raw"] == frame["raw"].name
                and digest(evidence.parent / p["file"]) != p["sha256"]
            ):
                raise ValueError("Reduction evidence changed")
    # A peer locates a test window only within the same acquisition visit.
    # A rejected or outside-slit trace never supplies a redshift prior.
    peers = [
        (f["lines"]["summary"], f["lines"]["record"].get("velocity_factor", 1))
        for f in frames.values()
        if "lines" in f
        and f is not frame
        and f["target"] == frame["target"]
        and f["visit"]
        and f["visit"] == frame["visit"]
        and not f["lines"]["summary"]["placement"]
        and f["lines"]["summary"]["z"] is not None
    ]
    if not host["placement"] and host["spectral"]["z"] is None and peers:
        shifted = [
            (1 + p["z"]) * factor / host.get("velocity_factor", 1) - 1
            for p, factor in peers
        ]
        if np.ptp(shifted) < 0.0015:
            inputs.update(
                peer_z=float(np.median(shifted)), peer=[p["sha256"] for p, _ in peers]
            )
    return inputs, arc


def key(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def render(frame, frames, root, folder, code):
    inputs, arc = inputs_for(frame, frames, root, code)
    dest = folder / (frame["raw"].stem + "_" + key(inputs))
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            stage = Path(temp) / "review"
            stage.mkdir()
            r, s = analysis.measure(frame, stage, inputs, arc)
            (stage / "trace.json").write_text(
                json.dumps(r, allow_nan=False, indent=2, default=lambda v: v.item())
            )
            path = stage / "trace.npz"
            np.savez_compressed(path, **s)
            plots.save([(r, path)], stage)
            if inputs_for(frame, frames, root, code)[0] != inputs:
                raise ValueError("Inputs changed during trace review")
            hashes = {p.name: digest(p) for p in stage.iterdir()}
            (stage / "hashes.json").write_text(json.dumps(hashes))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    hashes = json.loads((dest / "hashes.json").read_text())
    r = json.loads((dest / "trace.json").read_text())
    names = ["trace.json", "trace.npz"] + [
        n + suffix for n, _, _ in plots.panels(r) for suffix in (".pdf", ".jpg")
    ]
    if "companion" in r:
        names.append("Flux2D.fits")
    if r["inputs"] != inputs or any(digest(dest / n) != hashes.get(n) for n in names):
        raise ValueError("Saved trace evidence changed")
    frame["trace_review"] = dict(folder=dest, record=r)
    return dict(
        status=r["broad"]["status"],
        reason=r["broad"].get("summary", r["broad"]["reason"]),
        windows=r["broad"].get("windows"),
        emission_review=r.get("emission", {}).get("summary"),
        central_wings=r.get("emission", {}).get("candidate", False),
        along_slit=r.get("slit", {}).get("reason"),
        asymmetry=r.get("slit", {}).get("asymmetry"),
        broad_validation=r["broad"].get("validation"),
        preview=r["preview"]["10"],
        placement=r["placement"],
        seed=r["seed"],
        basis=r["basis"],
        delta_chi2=r["broad"].get("delta_chi2"),
        comparison=r["comparison"]["reason"],
        positive_bins=r["contrast"]["positive_bins"],
        weak_pairs=len(r["weak"]["hypotheses"]),
        accepted_redshift=None,
        accepted_broad=None,
        evidence=str(dest / "trace.json"),
        sha256=hashes["trace.json"],
    ), (r, dest / "trace.npz")


def repeat_flanks(reports):
    """Require the same line window and side in every exposure of a visit."""
    if any(
        r.get("placement")
        or r.get("seed") is None
        or not r.get("asymmetry")
        or r.get("basis") == "Extraction-mask trial seed"
        for r in reports
    ):
        return "Insufficient matched exposures"
    if np.ptp([r["seed"] for r in reports]) > 0.0015:
        return "Line windows disagree"
    sn = [r["asymmetry"]["snr"] for r in reports]
    if min(sn) >= 3:
        return "Positive side stronger in all exposures"
    if max(sn) <= -3:
        return "Negative side stronger in all exposures"
    return "No repeated 3σ side difference"


def diagnostics(frames, root, dest, day, issues):
    folder = dest / "trace-review"
    folder.mkdir(exist_ok=True, parents=True)
    sources = [
        *sorted(Path(__file__).parent.glob("*.py")),
        Path(calibration.__file__),
        Path(contamination.host_extract.__file__),
    ]
    code = key([digest(p) for p in sources])
    reports = {}
    items = []
    for name, f in frames.items():
        if "lines" not in f:
            continue
        try:
            reports[name], item = render(f, frames, root, folder, code)
            items.append(item)
        except Exception as exc:
            f["trace_error"] = str(exc)
            reports[name] = dict(status="unavailable", reason=str(exc))
            issues.append(f"{name} · Trace review unavailable. {exc}")
    # Do not pool conflicting exposure evidence into a single source claim.
    for name, report in reports.items():
        f = frames[name]
        if "trace_review" not in f:
            continue
        peers = [
            q
            for key, q in reports.items()
            if key != name
            and f["visit"]
            and f["visit"] == frames[key]["visit"]
            and f["target"] == frames[key]["target"]
        ]
        if peers:
            report["flank_repeat"] = repeat_flanks([report, *peers])
            f["trace_review"]["flank_repeat"] = report["flank_repeat"]
            mismatch = any(
                q["status"] != report["status"]
                or q.get("seed") is None
                or (
                    q["seed"] is not None
                    and report["seed"] is not None
                    and abs(q["seed"] - report["seed"]) > 0.0015
                )
                for q in peers
            )
            report["repeat_check"] = (
                "inconclusive"
                if mismatch or report["status"] in ("inconclusive", "unavailable")
                else "consistent local tests"
            )
            f["trace_review"]["repeat_check"] = report["repeat_check"]
    groups = {}
    for r, path in items:
        f = frames[r["raw"]]
        visit = f.get("visit") or {}
        group = (
            f["target"],
            visit.get("slit") or r["raw"],
            f.get("grism"),
            f.get("slit"),
        )
        with np.load(path, allow_pickle=False) as store:
            data = {
                k: store[k]
                for k in (
                    "w",
                    "r6_counts",
                    "r6_sigma",
                    "r10_counts",
                    "r10_sigma",
                    "peer_data",
                    "peer_err",
                )
                if k in store
            }
        groups.setdefault(group, []).append((r, data))
    for group in groups.values():
        review = contamination.visit(group)
        for r, _ in group:
            name = r["raw"]
            reports[name].update(
                review[name], components=r["components"], limits=r["limits"]
            )
            frames[name]["trace_review"].update(review[name])
            central = r.get("emission", {})
            masked = any(
                hit["near_core"]
                and any("Hα" in k or "Halpha" in k for k in hit["windows"])
                for hit in review[name]["cr_audit"]["overlaps"]
            )
            if r["placement"]:
                origin = r["placement"]
            elif masked:
                origin = "Hα affected by masking"
            elif central.get("candidate"):
                origin = "Central emission excess"
            elif (
                abs((r.get("slit", {}).get("asymmetry") or {}).get("snr", 0) or 0) >= 3
            ):
                origin = "Asymmetric emission along slit"
            else:
                origin = central.get("summary", "Insufficient line evidence")
            reports[name]["origin_check"] = frames[name]["trace_review"][
                "origin_check"
            ] = origin
    collages = []
    # One row keeps the 300 dpi sheet below common 32768-pixel image limits.
    for i in range(0, len(items), 2):
        chunk = items[i : i + 2]
        stem = folder / f"TraceReview_{day}_{key([p.parent.name for _,p in chunk])}"
        try:
            paths = [stem.with_suffix(s) for s in (".pdf", ".jpg")]
            manifest = stem.with_suffix(".json")
            if not manifest.exists():
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    plots.save(chunk, Path(tmp) / stem.name, day)
                    for path in paths:
                        (Path(tmp) / path.name).replace(path)
                    manifest.write_text(json.dumps([digest(p) for p in paths]))
            if json.loads(manifest.read_text()) != [digest(p) for p in paths]:
                raise ValueError("Collage changed")
            collages.append(stem)
        except Exception as exc:
            issues.append(f"Trace collage unavailable. {exc}")
    return reports, collages
