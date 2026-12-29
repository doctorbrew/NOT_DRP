#!/usr/bin/env python
"""Build a local NOT/ALFOSC observing-night log from saved reduction evidence."""

import base64
from collections import Counter
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import quote
import webbrowser

import click
from astropy.io import fits
from jinja2 import Environment, FileSystemLoader, StrictUndefined

if __package__:
    from .coadd_qc import read_replay
    from .spectrum_inputs import coadd_inputs
else:
    from coadd_qc import read_replay
    from spectrum_inputs import coadd_inputs


def inventory(raw, issues):
    frames, counts, files = {}, Counter(), []
    for path in sorted(raw.glob("A*.fits")):
        try:
            h = fits.getheader(path)
        except OSError as exc:
            issues.append(f"{path.name} unreadable. {exc}")
            continue
        if h.get("FILENAME") != path.name:
            continue
        role = h.get("IMAGECAT")
        standard = role == "CALIB" and h.get("IMAGETYP") == "STD"
        use = h.get("OBS_MODE") == "SPECTROSCOPY" and (standard or role == "SCIENCE")
        kind = (
            ("Standard" if standard else "Science")
            if use
            else (
                "Acquisition" if role == "ACQUISITION" else h.get("IMAGETYP", "Other")
            )
        )
        counts[kind] += 1
        files.append(
            dict(path=path, kind=kind, utc=h.get("DATE-OBS"), name=h.get("OBJECT"))
        )
        if use:
            frames[path.name] = dict(
                raw=path,
                target=h.get("OBJECT", "Unknown"),
                role=kind,
                utc=h.get("DATE-OBS", ""),
                seconds=h.get("EXPTIME"),
                airmass=h.get("AIRMASS"),
                grism=h.get("ALGRNM", ""),
                slit=h.get("ALAPRTNM", ""),
                observer=h.get("OBSERVER", ""),
                spec=None,
                image=None,
                traces={},
                visit=None,
                profile=None,
                history=[],
                version="",
            )
    if not files:
        raise ValueError(f"No original ALFOSC frames in {raw}")
    return dict(sorted(frames.items(), key=lambda item: item[1]["utc"])), counts, files


def acquisition(raw, run, frames, issues):
    """Require the original raw inventory, visit identity and saved figure stem."""
    if not run:
        return []
    try:
        report = json.loads((run / "report.json").read_text())
        inputs = [
            [p.name, p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(raw.glob("A*.fits"))
        ]
        if report["raw"] != str(raw.resolve()) or report["inputs"] != inputs:
            raise ValueError("raw inventory changed or belongs to a different night")
        for name, digest in report.get("figure_sha256", {}).items():
            if (
                Path(name).name != name
                or hashlib.sha256((run / name).read_bytes()).hexdigest() != digest
            ):
                raise ValueError(f"saved figure changed ({name})")
        rows = report["rows"]
        seen = set()
        for row in rows:
            names = row["science"].split()
            if (
                not names
                or len(set(names)) != len(names)
                or any(
                    n in seen
                    or n not in frames
                    or frames[n]["role"] != "Science"
                    or frames[n]["target"] != row["target"]
                    for n in names
                )
            ):
                raise ValueError("ambiguous acquisition membership")
            seen.update(names)
            if row["status"] not in (
                "INSIDE",
                "OUTSIDE",
                "REVIEW",
                "UNREGISTERED",
                "UNAVAILABLE",
            ):
                raise ValueError("unknown placement status")
            if row["status"] in ("OUTSIDE", "INSIDE"):
                float(row["cross_as"])
                float(row["width_as"])
            if "stem" in row:
                if Path(row["stem"]).name != row["stem"] or row["stem"] in (".", ".."):
                    raise ValueError("invalid figure name")
                slug = re.sub("[^A-Za-z0-9+_-]", "_", row["target"])
                if (
                    row.get("slit")
                    and row["stem"] != slug + "_" + Path(row["slit"]).stem
                ):
                    raise ValueError("inconsistent slit exposure")
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        issues.append(f"Acquisition report withheld. {exc}")
        return []
    for i, row in enumerate(rows):
        row["id"] = f"visit-{i}"
        row["files"] = []
        row["figure"] = None
        if row.get("stem") and row["status"] != "UNAVAILABLE":
            stem = run / (row["stem"] + "_acquisition")
            if stem.with_suffix(".jpg").is_file():
                row["figure"] = stem
            else:
                issues.append(f"{row['target']} has no saved acquisition JPG.")
            row["files"] = [
                p
                for p in sorted(run.iterdir())
                if p.is_file()
                and p.name.startswith(row["stem"] + "_")
                and p.suffix in (".fits", ".reg")
            ]
        for name in row["science"].split():
            frames[name]["visit"] = row
        if row["status"] != "INSIDE" or row.get("warnings"):
            status = "Outside slit" if row["status"] == "OUTSIDE" else row["status"]
            issues.append(
                f"{row['target']} · {status} · {row['science']}. {row.get('warnings','')}".rstrip()
            )
    return rows


def matches(h, frame):
    return (
        h.get("PYP_SPEC") == "not_alfosc"
        and h.get("TARGET") == frame["target"]
        and h.get("DATE-OBS") == frame["utc"]
        and h.get("DECKER") == frame["slit"]
        and h.get("DISPNAME") == frame["grism"].replace("#", "")
    )


def extractions(root, day, frames, issues):
    found = {}
    for path in sorted((root / "sci").glob(f"{day}-*/spec[12]d*.fits")):
        try:
            h = fits.getheader(path)
            name = h["FILENAME"]
            if name not in frames or not matches(h, frames[name]):
                raise ValueError("raw identity, time or setup mismatch")
            key = "spec" if path.name.startswith("spec1d") else "image"
            found.setdefault((name, key), []).append(path)
        except (ValueError, KeyError, OSError) as exc:
            issues.append(f"{path.name} withheld. {exc}")
    for (name, key), paths in found.items():
        frame = frames[name]
        if len(paths) != 1:
            issues.append(
                f"{name} has ambiguous {key} products. Check the science directories."
            )
            continue
        path = paths[0]
        if key == "image":
            frame[key] = path
            continue
        try:
            with fits.open(path) as hdus:
                h = hdus[0].header
                traces = {}
                for obj in hdus[1:]:
                    if not obj.name.startswith("SPAT"):
                        continue
                    if obj.name in traces:
                        raise ValueError("duplicate trace")
                    header = obj.header
                    traces[obj.name] = dict(
                        pos=header.get("SPAT_PIXPOS"),
                        sn=header.get("S2N"),
                        rms=header.get("WAVE_RMS"),
                        fwhm=header.get("FWHM"),
                        used=[],
                        flux="OPT_FLAM" in obj.columns.names,
                    )
                if not traces:
                    raise ValueError("no extracted trace")
                frame.update(
                    spec=path,
                    traces=traces,
                    history=list(h.get("HISTORY", [])),
                    version=h.get("VERSPYP", ""),
                )
        except (ValueError, KeyError, OSError, TypeError) as exc:
            issues.append(f"{path.name} withheld. {exc}")
    for name, f in frames.items():
        if f["role"] == "Science" and not f["visit"]:
            issues.append(f"{name} · {f['target']} has no matched acquisition report.")
        f["state"] = "No extraction"
        if f["spec"]:
            n = sum(t["flux"] for t in f["traces"].values())
            f["state"] = (
                "Flux columns"
                if n == len(f["traces"])
                else ("Mixed" if n else "Counts")
            )
        missing = [
            kind
            for kind, key in [("spec1d", "spec"), ("spec2d", "image")]
            if not f[key]
        ]
        if missing:
            issues.append(
                f"{name} · {f['target']} · No verified {' or '.join(missing)}."
            )


def ascii_exports(root, path, frame, trace=None):
    result = []
    for p in sorted(root.glob("*.ascii")):
        if not re.fullmatch(
            re.escape(path.stem + ("_" + trace if trace else "")) + r"_\d+\.ascii",
            p.name,
        ):
            continue
        meta = {}
        with p.open(errors="replace") as stream:
            for line in stream:
                if not line.startswith("#"):
                    break
                key, _, value = line[1:].partition("=")
                meta[key.strip()] = value.strip()
        if (
            meta.get("REQUESTED", meta.get("OBJECT")) == frame["target"]
            and meta.get("SPEC_SHA256") == hashlib.sha256(path.read_bytes()).hexdigest()
            and meta.get("DATE-OBS") == frame["utc"]
        ):
            result.append(p)
    return result


def placement_warning(frames):
    """Distinguish a confirmed miss from partial or unavailable placement evidence."""
    statuses = {
        (f["visit"] or {}).get("status") for f in frames if f["role"] == "Science"
    }
    if statuses == {"OUTSIDE"}:
        return "Outside slit"
    if "OUTSIDE" in statuses:
        return "Some exposures outside slit"
    return "Check slit placement" if statuses - {"INSIDE"} else ""


def products(root, frames, issues, additional):
    """Follow PypeIt HISTORY, including the actual trace selected in each exposure."""
    sources = {f["spec"].name: f for f in frames.values() if f["spec"]}
    panels = []
    for path in sorted(set(root.glob("*.fits")) | set(additional)):
        try:
            with fits.open(path) as hdus:
                h = hdus[0].header
                if (
                    h.get("QAONLY")
                    or len(hdus) < 2
                    or hdus[1].header.get("DMODCLS") != "OneSpec"
                ):
                    continue
                if "telluric" in hdus[1].columns.names:
                    issues.append(
                        f"{path.name} · Standalone telluric product excluded from coadds."
                    )
                    continue
                if h.get("FILENAME") not in frames:
                    continue
                if h.get("REJMODE") == "STICKY":
                    issues.append(
                        f"{path.name} · Rejection cycle recovered in {h['REJPASS']} passes. Review rejected pixels."
                    )
                first = frames[h["FILENAME"]]
                if not matches(h, first):
                    raise ValueError("coadd setup or epoch mismatch")
                pairs = coadd_inputs(h.get("HISTORY", []))
                members = [sources[spec] for spec, _ in pairs]
                if (
                    len(set(spec for spec, _ in pairs)) != len(pairs)
                    or first not in members
                    or any(
                        f["target"] != first["target"] or trace not in f["traces"]
                        for f, (_, trace) in zip(members, pairs)
                    )
                ):
                    raise ValueError("coadd membership mismatch")
                replay = None
                if len(pairs) > 1 and h.get("REJMODE") != "STICKY":
                    inputs = [(f["spec"], t) for f, (_, t) in zip(members, pairs)]
                    try:
                        replay = read_replay(inputs, path)
                        if replay and replay["state"] != "stable":
                            issues.append(
                                f"{path.name} · Rejection replay {replay['state']}. Review input pixels."
                            )
                    except (
                        ValueError,
                        KeyError,
                        TypeError,
                        OSError,
                        AttributeError,
                    ) as exc:
                        issues.append(
                            f"{path.name} · Rejection audit unavailable. {exc}"
                        )
                exports = ascii_exports(root, path, first)
                for f, (_, trace) in zip(members, pairs):
                    f["traces"][trace]["used"].append(path.name)
                warning = placement_warning(members)
                product = path.stem.removeprefix(first["target"] + "_")
                if warning and product == "OFFSLIT_unidentified":
                    product = "Coadd"
                panels.append(
                    dict(
                        path=path,
                        extension=1,
                        rejection=replay,
                        title=f"{first['target']} / {product}"
                        + (f" / {warning}" if warning else ""),
                        placement_warning=warning,
                        target=first["target"],
                        exports=exports,
                        members=[
                            (f["raw"].name, t) for f, (_, t) in zip(members, pairs)
                        ],
                    )
                )
        except (ValueError, OSError, KeyError, IndexError) as exc:
            issues.append(f"{path.name} withheld. {exc}")
    for name, f in frames.items():
        if (
            f["role"] != "Science"
            or not f["spec"]
            or any(t["used"] for t in f["traces"].values())
        ):
            continue
        for trace in f["traces"]:
            panels.append(
                dict(
                    path=f["spec"],
                    extension=trace,
                    target=f["target"],
                    title=f"{f['target']} / {Path(name).stem} / {trace}",
                    members=[(name, trace)],
                    exports=ascii_exports(root, f["spec"], f, trace),
                )
            )
    return panels


def publish(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)


def report_dir(day, root, output):
    if date.fromisoformat(day).isoformat() != day:
        raise ValueError("Expected YYYY-MM-DD")
    return (output or root.resolve() / "QA" / "nightly") / day


def open_report(path):
    """Ask the desktop to open the saved HTML, keeping relative links local."""
    path = path.resolve(strict=True)
    if sys.platform == "darwin":
        subprocess.run(["/usr/bin/open", str(path)], check=True, timeout=15)
    elif not webbrowser.open(path.as_uri()):
        raise OSError("No browser accepted the nightly log")


def build(day, root=Path("."), output=None, run=None, *, absolute_slit_loss=False):
    dest = report_dir(day, root, output)
    root = root.resolve()
    raw = root / "raw" / day
    issues = []
    frames, counts, files = inventory(raw, issues)
    if run is None:
        run = max((root / "QA" / "acquisition" / day).glob("run-*"), default=None)
    if run is not None:
        run = run.resolve()
    visits = acquisition(raw, run, frames, issues)
    if not visits:
        run = None
    extractions(root, day, frames, issues)
    events = []
    additional = set()
    for path in sorted((dest / "events").glob("*.json")):
        event = json.loads(path.read_text())
        if event["root"] == str(root):
            events.append(event)
            if event.get("output") and not event["error"]:
                additional.add(Path(event["output"]))
    latest = {(e["stage"], e["inputs"]): e for e in events}
    for event in latest.values():
        if event["error"]:
            issues.append(
                f"{event['stage']} failed · {event['inputs']} · {event['error']}"
            )
    panels = products(root, frames, issues, additional)
    daily = images = None
    if panels or any(f["image"] for f in frames.values()):
        try:
            if __package__:
                from .nightly_spectra import render, image_pairs
            else:
                from nightly_spectra import render, image_pairs
            daily = render(panels, day, dest / "figures")
            images = image_pairs(frames, day, dest / "figures", issues)
        except Exception as exc:
            issues.append(f"Spectral previews incomplete. {exc}")
        for panel in panels:
            if "error" in panel:
                issues.append(panel["title"] + " · " + panel["error"])
    for i, frame in enumerate(frames.values(), 1):
        frame["index"] = i
    sources = []
    for target in dict.fromkeys(f["target"] for f in frames.values()):
        rows = [f for f in frames.values() if f["target"] == target]
        target_visits = [v for v in visits if v["target"] == target]
        sources.append(
            dict(
                name=target,
                frames=rows,
                visits=target_visits,
                alias=next((v["alias"] for v in target_visits if v.get("alias")), ""),
                panels=[p for p in panels if p["target"] == target],
                warn=placement_warning(rows),
            )
        )
    archive = sorted(p for p in (root / "datasets").glob(day + "-*") if p.is_file())
    standards = {f["utc"]: f for f in frames.values() if f["role"] == "Standard"}
    responses = []
    for path in sorted((root / "sens").glob("*.fits")):
        try:
            h = fits.getheader(path)
            standard = standards.get(h.get("DATE-OBS"))
            if not standard:
                continue
            if (
                h.get("PYP_SPEC") != "not_alfosc"
                or h.get("DISPNAME") != standard["grism"].replace("#", "")
                or h.get("DECKER") != standard["slit"]
            ):
                issues.append(
                    f"{path.name} · Standard setup mismatch. Response withheld."
                )
                continue
            responses.append(dict(path=path, target=standard["target"]))
        except OSError:
            issues.append(f"Unreadable response {path.name}")
    qc = None
    if responses or any(f["image"] for f in frames.values()):
        try:
            if __package__:
                from .nightly_qc import diagnostics
            else:
                from nightly_qc import diagnostics
            qc = diagnostics(frames, responses, day, dest / "figures", issues)
        except Exception as exc:
            issues.append(f"QC previews incomplete. {exc}")
    validation = {
        "coadd_rejection": {
            p["path"].name: p["rejection"] for p in panels if p.get("rejection")
        }
    }
    collages = {}
    if frames:
        try:
            if __package__:
                from .nightly_review import review
            else:
                from nightly_review import review
            cache = (run.parent if run else root / "QA" / "acquisition" / day) / "cache"
            checks, collages = review(
                root, day, frames, panels, cache, dest / "figures", issues
            )
            validation.update(checks)
        except Exception as exc:
            issues.append(f"Exposure checks incomplete. {exc}")
    if __package__:
        from .calibration_audit import provenance
    else:
        from calibration_audit import provenance
    if __package__:
        from .identity import identify
    else:
        from identity import identify
    validation["identity"] = {}
    for name, f in frames.items():
        if f["role"] == "Science":
            ident = f["identity"] = validation["identity"][name] = identify(f)
            used = [t for t, m in f["traces"].items() if m["used"]]
            if ident["trace"] and used and used != [ident["trace"]]:
                ident["verdict"] = "Check selected trace"
                issues.append(f"{name} · Selected trace differs from acquisition")
            if (
                ident["placement"] == "INSIDE"
                and ident["verdict"] != "Target trace matched"
                and "checks" in f
            ):
                f["checks"]["flags"].append(ident["verdict"])
    validation["responses"] = {}
    for name, f in frames.items():
        if f["spec"] and f["role"] == "Science":
            try:
                info = provenance(f["spec"], root) or dict(
                    response="Unknown", warning="Missing response history"
                )
                if info:
                    validation["responses"][name] = info
                    f["response_audit"] = info
                    if info["warning"]:
                        issues.append(f"{name} · {info['warning']}")
            except (OSError, KeyError, ValueError) as exc:
                issues.append(f"{name} · Could not verify response. {exc}")
    host_collages = []
    if any(
        f["role"] == "Science" and f["spec"] and f["image"] for f in frames.values()
    ):
        try:
            if __package__:
                from .host_lines import nightly as host_lines
            else:
                from host_lines import nightly as host_lines
            validation["host_lines"], host_collages = host_lines.diagnostics(
                frames, dest, day, issues
            )
        except Exception as exc:
            issues.append(f"Host line checks unavailable. {exc}")
    trace_collages = []
    if any("lines" in f for f in frames.values()):
        try:
            if __package__:
                from .trace_review import nightly as trace_review
            else:
                from trace_review import nightly as trace_review
            validation["trace_review"], trace_collages = trace_review.diagnostics(
                frames, root, dest, day, issues
            )
            if __package__:
                from .nightly_line_limits import unresolved
            else:
                from nightly_line_limits import unresolved
            import numpy as np

            for name, frame in frames.items():
                review = frame.get("trace_review")
                if not review or "emission" not in review["record"]:
                    continue
                try:
                    with np.load(
                        review["folder"] / "trace.npz", allow_pickle=False
                    ) as data:
                        bounds = unresolved(review["record"], data)
                    validation["trace_review"][name]["window_limits"] = bounds
                    review["window_limits"] = bounds
                except (KeyError, ValueError, OSError, np.linalg.LinAlgError) as exc:
                    issues.append(f"{name} · Window limits unavailable. {exc}")
        except Exception as exc:
            issues.append(f"Trace checks unavailable. {exc}")
    assets = {}
    telluric_collage = None
    if any(p["extension"] == 1 for p in panels):
        try:
            if __package__:
                from . import nightly_telluric
            else:
                import nightly_telluric
            for panel in panels:
                if (
                    panel["extension"] == 1
                    and not panel["placement_warning"]
                    and any(
                        frames[n].get("identity", {}).get("trace") != t
                        for n, t in panel["members"]
                    )
                ):
                    panel["placement_warning"] = "Check selected trace"
            validation["telluric"], telluric_collage = nightly_telluric.diagnostics(
                panels, day, dest / "figures", issues
            )
        except Exception as exc:
            issues.append(f"Telluric checks unavailable. {exc}")

    if __package__:
        from .trace_review.products import publish as science_spectrum
    else:
        from trace_review.products import publish as science_spectrum
    validation["science_products"] = {}
    for name, f in frames.items():
        if "trace_review" not in f:
            continue
        try:
            result = science_spectrum(f, absolute_slit_loss)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            result = dict(reason=str(exc))
            issues.append(f"{name} · Science product unavailable. {exc}")
        validation["science_products"][name] = result
        f["derived"] = result
        f["derived_files"] = {
            k: Path(v["path"]) for k, v in result.items() if isinstance(v, dict)
        }
    if __package__:
        from . import repeat_review
    else:
        import repeat_review
    for f in frames.values():
        if f.get("image") and "expected_px" in f.get("identity", {}):
            try:
                f["match_plot"] = repeat_review.trace_plot(f, dest / "figures")
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                issues.append(f"{f['raw'].name} · Trace overlay unavailable. {exc}")
    validation["member_comparisons"] = {}
    for panel in panels:
        if panel["extension"] != 1:
            continue
        try:
            panel["repeat"] = repeat_review.compare(panel, frames)
            validation["member_comparisons"][str(panel["path"])] = panel["repeat"]
        except (KeyError, ValueError, OSError) as exc:
            issues.append(f"{panel['path'].name} · Repeat spectra unavailable. {exc}")
    try:
        validation["epochs"] = repeat_review.epochs(frames, dest, day)
        for source in sources:
            pair = validation["epochs"].get(source["name"])
            if pair:
                source["epochs"] = pair
                if "figure" in pair:
                    source["epoch_plot"] = Path(pair["figure"])
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        issues.append(f"Multi-night review unavailable. {exc}")

    def data(path):
        content = path.read_bytes()
        assets[link(path)] = hashlib.sha256(content).hexdigest()
        mime = {".jpg": "image/jpeg", ".pdf": "application/pdf"}[path.suffix]
        return "data:" + mime + ";base64," + base64.b64encode(content).decode("ascii")

    def link(path):
        return quote(os.path.relpath(path, dest))

    env = Environment(
        loader=FileSystemLoader(str(Path(__file__).parent)),
        autoescape=True,
        undefined=StrictUndefined,
    )
    env.globals.update(data=data, link=link)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    collage = run / ("SlitPlacement_" + day) if run else None
    if collage and not collage.with_suffix(".jpg").is_file():
        issues.append("Missing acquisition collage.")
        collage = None
    html = env.get_template("nightly_log.html").render(
        day=day,
        stamp=stamp,
        frames=frames,
        counts=counts,
        files=files,
        sources=sources,
        issues=issues,
        events=events,
        archive=archive,
        qc=qc,
        collages=collages,
        telluric_collage=telluric_collage,
        host_collages=host_collages,
        trace_collages=trace_collages,
        has_lines=any("lines" in f or "line_error" in f for f in frames.values()),
        responses=responses,
        run=run,
        collage=collage,
        daily=daily,
        images=images,
        outside=[v for v in visits if v["status"] == "OUTSIDE"],
        extracted=sum(bool(f["spec"]) for f in frames.values()),
        coadds=sum(p["extension"] == 1 for p in panels),
    )
    manifest = dict(
        day=day,
        generated=stamp,
        root=str(root),
        acquisition=str(run.resolve()) if run else None,
        raw=list(frames),
        issues=issues,
        sha256=assets,
        validation=validation,
    )
    publish(dest / "report.json", json.dumps(manifest, indent=2))
    publish(dest / "index.html", html)
    return dest / "index.html"


@click.command()
@click.argument("day")
@click.option(
    "--root", type=click.Path(path_type=Path, file_okay=False, exists=True), default="."
)
@click.option(
    "--output",
    type=click.Path(path_type=Path, file_okay=False),
    help="Parent of dated reports.",
)
@click.option(
    "--acquisition-run",
    "run",
    type=click.Path(path_type=Path, file_okay=False, exists=True),
)
@click.option(
    "--open", "show", is_flag=True, help="Open the refreshed log in a browser."
)
@click.option(
    "--open-only", is_flag=True, help="Open the saved log without rebuilding it."
)
@click.option(
    "--refresh-photometry",
    is_flag=True,
    help="Update public Fink ZTF photometry and missing SVO profiles before rebuilding.",
)
@click.option(
    "--absolute-slit-loss",
    is_flag=True,
    default=False,
    help="Also write a transmission-corrected point spectrum for supported exposures.",
)
def main(
    day,
    root,
    output,
    run,
    show,
    open_only,
    refresh_photometry,
    absolute_slit_loss=False,
):
    """Refresh or view saved products offline unless --refresh-photometry is requested."""
    if open_only and (absolute_slit_loss or show or run or refresh_photometry):
        raise click.UsageError(
            "--open-only cannot be combined with refresh or rebuild options"
        )
    try:
        if open_only:
            path = report_dir(day, root, output) / "index.html"
            if not path.is_file():
                raise click.ClickException(f"No saved nightly log at {path}")
        else:
            if refresh_photometry:
                if __package__:
                    from .acquisition_catalogs import refresh_photometry as fetch
                else:
                    from acquisition_catalogs import refresh_photometry as fetch
                report_dir(day, root, output)
                frames, _, _ = inventory(root / "raw" / day, [])
                if run and not acquisition(
                    root.resolve() / "raw" / day, run, frames, []
                ):
                    raise click.ClickException(
                        "Check the acquisition run before refreshing its cache"
                    )
                cache = (
                    run.parent if run else root / "QA" / "acquisition" / day
                ) / "cache"
                fetch(
                    [f["target"] for f in frames.values() if f["role"] == "Science"],
                    cache,
                )
            path = build(day, root, output, run, absolute_slit_loss=absolute_slit_loss)
        click.echo(path)
        if show or open_only:
            open_report(path)
    except (ValueError, OSError, subprocess.SubprocessError, webbrowser.Error) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
