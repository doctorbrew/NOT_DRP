#!/usr/bin/env python
"""Nightly NOT/ALFOSC acquisition diagnostics, independent of spectral extraction."""

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import tempfile

import click
import numpy as np
from astropy.io import fits

if __package__:
    from . import acquisition_geometry as geom
    from .acquisition_catalogs import REFERENCE_POLICY, ZTF_ID, TNS_ID, references
else:
    import acquisition_geometry as geom
    from acquisition_catalogs import REFERENCE_POLICY, ZTF_ID, TNS_ID, references


def visits(raw):
    """Match original science frames to the last acquisition, never past a retry."""
    headers = []
    for path in sorted(raw.glob("A*.fits")):
        try:
            h = fits.getheader(path)
        except OSError as exc:
            click.echo(f"WARNING: unreadable {path}: {exc}", err=True)
            continue
        if path.name == h.get("FILENAME") and h.get("IMAGECAT") in (
            "ACQUISITION",
            "SCIENCE",
        ):
            headers.append(h)
    recent, groups = [], {}
    for h in sorted(headers, key=lambda a: a["DATE-OBS"]):
        if h["IMAGECAT"] == "ACQUISITION":
            recent.append(h)
            continue
        if h.get("OBS_MODE") != "SPECTROSCOPY":
            continue
        try:
            pair = match(h, recent)
            key = pair[1]["FILENAME"]
            if key not in groups:
                groups[key] = (pair, [], "")
        except (KeyError, ValueError, TypeError) as exc:
            key = h["FILENAME"]
            groups[key] = (None, [], str(exc))
        groups[key][1].append(h)
    return groups.values()


def match(science, recent):
    def age(a, b):
        return (
            datetime.fromisoformat(a["DATE-OBS"])
            - datetime.fromisoformat(b["DATE-OBS"])
        ).total_seconds()

    if not recent or not science.get("TCSTGT"):
        raise ValueError("Missing acquisition or target")
    sl = recent[-1]
    if (
        sl["ALAPRTNM"] != science["ALAPRTNM"]
        or sl["ALAPRORI"] != "Horizontal"
        or not 0 < age(science, sl) < 7200
    ):
        raise ValueError("Check final acquisition, slit and timing")
    # A sequence can contain several slit checks following the final open frame.
    for i in reversed(range(len(recent))):
        op = recent[i]
        if (
            op["TCSTGT"] != science["TCSTGT"]
            or op.get("GROUPID") != science.get("GROUPID")
            or op["OBS_MODE"] != "IMAGING"
            or not op["ALGRNM"].startswith("Open")
            or age(sl, op) > 600
        ):
            break
        if op["ALAPRTNM"] == "Open":
            if (
                op["DETWIN1"] != sl["DETWIN1"]
                or age(sl, op) <= 0
                or any(a[k] != 1 for a in (op, sl) for k in ("DETXBIN", "DETYBIN"))
            ):
                break
            if (
                not np.allclose(
                    [sl["RA"], sl["DEC"]],
                    [science["RA"], science["DEC"]],
                    atol=1e-6,
                    rtol=0,
                )
                or abs(sl["FIELD"] - science["FIELD"]) > 0.1
                or abs(op["FIELD"] - sl["FIELD"]) > 0.1
            ):
                raise ValueError("Pointing or field angle changed")
            wide = recent[i - 1] if i else None
            if wide and not (
                wide["TCSTGT"] == science["TCSTGT"]
                and wide.get("GROUPID") == sl.get("GROUPID")
                and wide["ALAPRTNM"] == "Open"
                and wide["DETXBIN"] == 2
                and age(op, wide) < 600
            ):
                wide = None
            return op, sl, wide
        if op["ALAPRTNM"] != sl["ALAPRTNM"]:
            break
    raise ValueError("No matching unbinned open and through-slit acquisition pair")


def export(stem, data, w, h, positions, label, edges):
    header = w.to_header()
    for k in (
        "FILENAME",
        "DATE-OBS",
        "EXPTIME",
        "TCSTGT",
        "ALAPRTNM",
        "DETWIN1",
        "DETXBIN",
        "DETYBIN",
    ):
        header[k] = h[k]
    header["HISTORY"] = (
        "QA only. Counts above 1e6 replaced by median. Gaia DR3 registration."
    )
    if h["ALAPRTNM"] != "Open":
        header["HISTORY"] = "Slit WCS transferred using relative telescope pointing."
    fits.writeto(str(stem) + ".fits", data.astype("f4"), header)
    with open(str(stem) + ".reg", "w") as stream:
        print("# Region file format: DS9 version 4.1\nimage", file=stream)
        for (x, y), kind, name in zip(
            w.all_world2pix(positions, 1),
            ["cross", "circle"],
            [label, "Fink ZTF median"],
        ):
            print(
                f"point({x:.3f},{y:.3f}) # point={kind} 10 color=red text={{{name}}}",
                file=stream,
            )
        for (x, y), (u, v) in w.all_world2pix(edges, 1).reshape(2, 2, 2):
            print(
                f"line({x:.3f},{y:.3f},{u:.3f},{v:.3f}) # color=blue width=2",
                file=stream,
            )


def analyze(raw, pair, science, cache, offline, out, stats, warnings):
    op, sl, wide = pair
    o, wo, _ = geom.frame(raw / op["FILENAME"])
    s, ws, _ = geom.frame(raw / sl["FILENAME"])
    width = float(sl["ALAPRTNM"].split("_")[1])
    scale = abs(np.linalg.det(wo.wcs.cd)) ** 0.5 * 3600
    cen, fwhm, profile, sub = geom.measure_slit(s, width / scale)
    x = s.shape[1] // 2
    centre = np.array([x, cen])
    shift = ws.all_world2pix(wo.all_pix2world([centre], 0), 0)[0] - centre
    if not np.isfinite(shift).all() or np.linalg.norm(shift) > 30:
        raise ValueError("Check large acquisition offset")
    stats.update(
        open=op["FILENAME"],
        slit=sl["FILENAME"],
        slit_utc=sl["DATE-OBS"],
        width_as=width,
        midrow_zero_based=cen,
        sky_slit_fwhm_as=fwhm * scale,
        pointing_dx_pix=shift[0],
        pointing_dy_pix=shift[1],
    )
    direct = None
    try:
        direct = geom.direct_shift(
            o, sub, profile, cen, shift, sl["EXPTIME"] / op["EXPTIME"]
        )
        stats.update(fit_dx_pix=direct[0], fit_dy_pix=direct[1])
    except ValueError as exc:
        warnings.append(str(exc))
    fit = None
    try:
        origin, alias, label, pts, stars, template = references(
            science, cache, offline, warnings
        )
        stats.update(
            alias=alias,
            position_source=label,
            centroid_source="Fink" if len(pts) else label,
            ra_deg=origin[0],
            dec_deg=origin[1],
            n_ztf=len(pts),
        )
        if stars is not None:
            try:
                fit, scale, n, rms = geom.solve(o, wo, op, stars, origin)
                stats["registration"] = "direct"
            except (ValueError, RuntimeError):
                try:
                    fit, scale, n, rms = geom.solve(o, wo, op, stars, origin, deep=True)
                    stats["registration"] = "deep"
                except (ValueError, RuntimeError):
                    try:
                        if wide is None:
                            raise
                        d, w, _ = geom.frame(raw / wide["FILENAME"])
                        wf, _, nw, rw = geom.solve(d, w, wide, stars, origin)
                        fit, scale, ties, rms, checks, delta = geom.transfer(
                            o, wo, op, stars, origin, d, wf, rw
                        )
                        n = nw
                        stats.update(registration="wide transfer", transfer_n=ties,
                                     direct_checks=checks, transfer_delta_as=delta)
                    except (ValueError, RuntimeError) as failure:
                        try:
                            fit, scale, n, rms = geom.sparse_registration(o, wo, op, stars, origin)
                        except (ValueError, RuntimeError) as sparse:
                            raise ValueError(f"{failure}. Sparse check: {sparse}") from sparse
                        stats.update(registration="sparse rigid", sparse_loo_as=rms)
                        warnings.append(str(failure))
            stats.update(gaia_n=n, gaia_radial_rms_as=rms)
    except Exception as exc:
        warnings.append(f"Sky registration failed ({exc})")
    slit, offsets = None, []
    if fit is not None:
        slit = fit.deepcopy()
        slit.wcs.crpix += shift
        slit.wcs.set()
        positions = [origin]
        if len(pts):
            # Unwrap RA about the source before taking coordinate-wise medians.
            pts[:, 0] = origin[0] + (pts[:, 0] - origin[0] + 180) % 360 - 180
            median = np.median(pts, axis=0)
            median[0] %= 360
            positions.append(median)
            cross = (slit.all_world2pix(pts, 0)[:, 1] - cen) * scale
            stats.update(
                median_ra_deg=median[0],
                median_dec_deg=median[1],
                n_inside=int(sum(abs(cross) <= width / 2)),
                ztf_min_cross_as=min(cross),
                ztf_max_cross_as=max(cross),
            )
        offsets = (slit.all_world2pix(positions, 0) - centre) * scale
        delta = offsets[-1, 1]
        stats.update(catalog_cross_as=offsets[0, 1], cross_as=delta, scale_as_pix=scale,
                     along_as=offsets[-1,0], edge_margin_as=width/2-abs(delta),
                     position_scatter_as=float(np.std(cross)) if len(pts)>1 else None)
        if direct is not None:
            stats["fit_cross_as"] = delta + (direct - shift)[1] * scale
        reasons = []
        if stats.get("registration") == "wide transfer":
            reasons.append("Indirect registration via wide acquisition")
        if stats.get("registration") == "sparse rigid":
            reasons.append("Sparse field · verify placement")
        if direct is None or np.linalg.norm(direct - shift) * scale > 0.25:
            reasons.append("Unconfirmed pointing shift")
        if abs(abs(delta) - width / 2) <= max(0.25, 2 * rms):
            reasons.append("Position near slit edge")
        if label == "TCS" and not len(pts):
            reasons.append("Only telescope catalogue position available")
        if label == "TCS" and len(pts) == 1:
            reasons.append("Single Fink detection without TNS confirmation")
        if len(pts) and (
            0 < stats["n_inside"] < len(pts)
            or (abs(offsets[0, 1]) <= width / 2) != (abs(delta) <= width / 2)
        ):
            reasons.append("Positions disagree on slit inclusion")
        if np.max(abs(offsets)) > 6:
            reasons.append("Position outside central plot")
        warnings.extend(reasons)
        stats["status"] = "OUTSIDE" if abs(delta) > width / 2 else "INSIDE"
        if reasons:
            stats["status"] = "REVIEW"
        edges = slit.all_pix2world(
            [
                [u, cen + dy]
                for dy in (-width / (2 * scale), width / (2 * scale))
                for u in (x // 4, 2 * x - x // 4)
            ],
            0,
        )
        stem = stats["stem"]
        export(out / (stem + "_open"), o, fit, op, positions, label, edges)
        export(out / (stem + "_slit"), s, slit, sl, positions, label, edges)
        if wide is not None:
            try:
                d, w, _ = geom.frame(raw / wide["FILENAME"])
                wf, _, nw, rw = geom.solve(d, w, wide, stars, origin)
                stats.update(
                    wide=wide["FILENAME"], wide_gaia_n=nw, wide_gaia_radial_rms_as=rw
                )
                export(out / (stem + "_wide"), d, wf, wide, positions, label, edges)
            except Exception as exc:
                warnings.append(f"Wide frame unavailable ({exc})")
    else:
        stats["status"] = "UNREGISTERED"
        template = None
    views, extent = geom.cutouts(o, sub, shift, cen, scale, slit, template)
    if views[0] is None and fit is not None:
        warnings.append("No usable reference cutout")
    return stats, views, extent, offsets


def reference_inputs(cache, rows):
    """Fingerprint the broker inputs so refreshed positions invalidate reuse."""
    files = {}
    charts = cache/"finding_charts.json"
    if charts.is_file():
        files[charts.name]=hashlib.sha256(charts.read_bytes()).hexdigest()
    for row in rows:
        target = row["target"]
        if not (ZTF_ID.fullmatch(target) or TNS_ID.fullmatch(target)):
            continue
        for provider in ("tns", "fink"):
            path = cache / f"{target}_{provider}.json"
            if path.is_file():
                files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def generate(raw, root, offline=False, reuse=False):
    """Keep immutable nightly runs. Reuse complete products for unchanged inputs."""
    day = raw.name
    if datetime.strptime(day, "%Y-%m-%d").date().isoformat() != day or not raw.is_dir():
        raise ValueError("Expected raw/YYYY-MM-DD")
    dest = root / day
    cache = dest / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    inputs = [
        [p.name, p.stat().st_size, p.stat().st_mtime_ns]
        for p in sorted(raw.glob("A*.fits"))
    ]
    if not inputs:
        raise ValueError(f"No ALFOSC frames in {raw}")
    prior = max(dest.glob("run-*/report.json"), default=None)
    if reuse and prior:
        report = json.loads(prior.read_text())
        if (
            report.get("reference_policy") == REFERENCE_POLICY
            and report.get("reference_sha256")
            == reference_inputs(cache, report["rows"])
            and report.get("reference_sha256")
            == reference_inputs(prior.parent, report["rows"])
            and report.get("raw") == str(raw.resolve())
            and report["inputs"] == inputs
            and report["complete"]
            and all((prior.parent / p).is_file() for p in report["products"])
        ):
            return prior.parent, report["rows"]
    if __package__:
        from .acquisition_plot import draw
    else:
        from acquisition_plot import draw
    rows, panels = [], []
    with tempfile.TemporaryDirectory(dir=dest) as work:
        out = Path(work) / ("run-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        out.mkdir()
        for pair, frames, reason in visits(raw):
            h = frames[0]
            stats = dict(
                target=h["OBJECT"],
                science=" ".join(f["FILENAME"] for f in frames),
                status="UNAVAILABLE",
            )
            warnings = []
            if pair:
                slug = re.sub("[^A-Za-z0-9+_-]", "_", h["OBJECT"])
                stats["stem"] = slug + "_" + Path(pair[1]["FILENAME"]).stem
                try:
                    panel = analyze(raw, pair, h, cache, offline, out, stats, warnings)
                    draw([panel], day, out / (stats["stem"] + "_acquisition"))
                    panels.append(panel)
                except Exception as exc:
                    warnings.append(f"{type(exc).__name__}: {exc}")
                    stats["status"] = "UNAVAILABLE"
            else:
                warnings.append(reason)
            stats["warnings"] = " | ".join(warnings)
            rows.append(stats)
        if not rows:
            raise ValueError("No original science spectra found")
        if panels:
            draw(panels, day, out / ("SlitPlacement_" + day))
        with (out / "measurements.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
            )
            writer.writeheader()
            writer.writerows(rows)
        snapshots = reference_inputs(cache, rows)
        for name in snapshots:
            (out / name).write_bytes((cache / name).read_bytes())
        report = dict(
            reference_policy=REFERENCE_POLICY,
            reference_sha256=snapshots,
            raw=str(raw.resolve()),
            inputs=inputs,
            rows=rows,
            products=[p.name for p in out.iterdir()],
            figure_sha256={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in out.iterdir()
                if p.suffix in (".pdf", ".jpg")
            },
            complete=all(
                r["status"] not in ("UNAVAILABLE", "UNREGISTERED")
                and "Fink cache missing" not in r["warnings"]
                and "Fink detections unavailable" not in r["warnings"]
                and "TNS unavailable" not in r["warnings"]
                for r in rows
            ),
        )
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        published = dest / out.name
        out.rename(published)
    return published, rows


def automatic(raw, offline=False):
    """Keep extraction independent of optional measurements and plotting."""
    try:
        announce(generate(Path(raw), Path("QA/acquisition"), offline, reuse=True))
    except Exception as exc:
        click.echo(f"WARNING: acquisition QA unavailable for {raw}: {exc}", err=True)


def announce(result):
    path, rows = result
    click.echo(f"Acquisition QA in {path}")
    for r in rows:
        offset = f" ({r['cross_as']:+.2f} arcsec)" if "cross_as" in r else ""
        click.echo(
            f"{r['target']} {r['science']}  {r['status']}{offset}  {r['warnings']}".rstrip()
        )


if __package__:
    from .nightly_hook import logged
else:
    from nightly_hook import logged


@click.command()
@click.argument("raw", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default="QA/acquisition",
    show_default=True,
)
@click.option(
    "--offline", is_flag=True, help="Only use previously cached reference data."
)
@logged("Acquisition QA", "raw")
def main(raw, output, offline):
    """Regenerate an observing night from its raw/YYYY-MM-DD folder."""
    result = generate(raw, output, offline)
    announce(result)
    if any(r["status"] in ("UNAVAILABLE", "UNREGISTERED") for r in result[1]):
        raise click.ClickException(
            "Incomplete acquisition QA. Inspect measurements.csv."
        )


if __name__ == "__main__":
    main()
