"""Read-only checks on matched ALFOSC exposures and their actual coadd members."""

from collections import defaultdict
from pathlib import Path
import re
import hashlib

import numpy as np
from astropy.io import fits
from astropy.time import Time

if __package__:
    from . import nightly_wavelength as wavelength, photometry_qc as phot
    from .acquisition_catalogs import fink_snapshot, fink_path
    from .nightly_qc import BANDS, Diagnostic, save, read_profiles
    from . import nightly_review_plots as plots, slit_losses
else:
    import nightly_wavelength as wavelength, photometry_qc as phot
    from acquisition_catalogs import fink_snapshot, fink_path
    from nightly_qc import BANDS, Diagnostic, save, read_profiles
    import nightly_review_plots as plots
    import slit_losses


def spectrum(data, prefix="", fluxed=True):
    """Preserve native sampling and gaps. No unit conversions between extraction types."""
    key = prefix + ("FLAM" if fluxed else "COUNTS")
    keys = (
        (prefix + "WAVE", key, key + "_IVAR", prefix + "MASK")
        if prefix
        else ("wave", "flux", "ivar", "mask")
    )
    x, y, v, m = [np.asarray(data[k], float).ravel() for k in keys]
    valid = (m == 1) & (v > 0) & np.isfinite(x + y + v) & (x >= 4000) & (x <= 9000)
    if not valid.any() or np.any(np.diff(x[valid]) <= 0):
        raise ValueError("No ordered optical spectrum")
    return x.copy(), np.where(valid, y, np.nan)


def compare_members(panel, frames):
    with fits.open(panel["path"]) as hd:
        fluxed = bool(hd[1].header.get("FLUXED"))
        combined = spectrum(hd[1].data, fluxed=fluxed)
    series = []
    for name, trace in panel["members"]:
        with fits.open(frames[name]["spec"]) as hd:
            data = hd[trace].data
            series.append((Path(name).stem, *spectrum(data, "OPT_", fluxed)))
    return series + [("Coadd", *combined)], fluxed


def wing_fraction(profile, trace):
    """A signed wing/core ratio. Nearby objects and seeing also contribute."""
    if trace not in profile.apertures:
        return None
    centre, _ = profile.apertures[trace]
    signal = profile.observed - profile.sky
    x = np.abs(np.arange(len(signal)) - centre)
    core = (x < 8) & np.isfinite(signal)
    wings = (x >= 12) & (x < 24) & np.isfinite(signal)
    if core.sum() < 12 or wings.sum() < 18 or signal[core].sum() <= 0:
        return None
    return float(signal[wings].mean() / signal[core].mean())


def extraction(frame, trace, profiles):
    with fits.open(frame["spec"]) as hd:
        data = hd[trace].data
        fluxed = "OPT_FLAM" in data.names and "BOX_FLAM" in data.names
        opt = spectrum(data, "OPT_", fluxed)
        box = spectrum(data, "BOX_", fluxed)
    ratios = []
    for lo, hi in BANDS:
        medians = []
        for x, y in (opt, box):
            values = y[(x >= lo) & (x < hi) & np.isfinite(y)]
            medians.append(float(np.median(values)) if len(values) >= 30 else None)
        a, b = medians
        ratios.append(b / a if a and a > 0 and b is not None else None)
    wings = [wing_fraction(p, trace) for p in profiles]
    flags = []
    if sum(w is not None and w > 0.10 for w in wings) >= 2:
        flags.append("Extended wings / possible host or neighbour")
    if sum(v is not None and abs(v - 1) > 0.20 for v in ratios) >= 2:
        flags.append("Extraction dependent flux")
    if len(wings) != len(BANDS) or any(v is None for v in ratios + wings):
        flags.append("Incomplete spatial or aperture check")
    return dict(
        trace=trace, box_over_optimal=ratios, wing_over_core=wings, flags=flags
    ), ([("Optimal", *opt), ("Boxcar", *box)], fluxed)


def host_trial(path, frame):
    """Only show a separately requested trial tied to these exact two input files."""
    with fits.open(path) as hd:
        h = hd[0].header
        if (
            not h.get("QAONLY")
            or h["FILENAME"] != frame["raw"].name
            or h["TARGET"] != frame["target"]
            or h["TRACEID"] not in frame["traces"]
        ):
            raise ValueError("Host trial identity mismatch")
        for key, source in (("SHA1D", frame["spec"]), ("SHA2D", frame["image"])):
            if hashlib.sha256(source.read_bytes()).hexdigest() != h[key]:
                raise ValueError("Host trial input changed")
        curves = [
            (name, *spectrum(hd[ext].data))
            for name, ext in (
                ("Original optimal", "ORIGINAL"),
                ("Point-source trial", "POINT"),
            )
        ]
        chi = hd["POINT"].data["chi2red"]
        valid = np.isfinite(curves[1][2]) & np.isfinite(chi)
        if not valid.any():
            raise ValueError("No valid host-fit residuals")
        return dict(
            trace=h["TRACEID"],
            seeing_px=h["PSFFWHM"],
            file=path.name,
            chi2red=float(np.median(chi[valid])),
        ), (curves, True)


def photometry(panel, frames, cache):
    target = panel["target"]
    if not re.fullmatch(r"ZTF\d{2}[a-z]{7}", target, re.I):
        raise ValueError("No exact ZTF identifier")
    members = [frames[name] for name, _ in panel["members"]]
    seconds = np.array([f["seconds"] for f in members], float)
    if not np.all(np.isfinite(seconds) & (seconds > 0)):
        raise ValueError("Invalid exposure times")
    mid = float(
        np.average(
            Time([f["utc"] for f in members], scale="utc").mjd + seconds / 172800,
            weights=seconds,
        )
    )
    source = fink_path(cache, target)
    snapshot = fink_snapshot(target, cache) if source.exists() else {}
    records = snapshot.get("data", [])
    profiles = list(phot.filters(cache / "filters"))
    result = phot.validate(panel["path"], records, profiles, mid)
    result["fetched"] = snapshot.get("fetched")
    result["provider"] = "Fink"
    result["photometry_sha256"] = (
        hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None
    )
    placements = {(f["visit"] or {}).get("status") for f in members}
    if placements != {"INSIDE"}:
        result["status"] = "outside_slit" if placements == {"OUTSIDE"} else "identity_unverified"
        result["flags"] = [result["status"]]
        result.pop("delta_gr", None)
        for b in result["bands"].values():
            b.pop("delta_mag", None)
            b.pop("ratio", None)
    points = {b: phot.nightly(records, target, mid, b) for b in ("g", "r")}
    return result, (result, points), source


def initial_flags(frame):
    flags = []
    if frame["role"] == "Science":
        status = (frame["visit"] or {}).get("status", "UNAVAILABLE")
        if status != "INSIDE":
            flags.append("Placement " + status)
    if isinstance(frame["spec"], Path) and (
        frame["spec"].parent / "reduction-evidence" / "sky-retry.json"
    ).is_file():
        flags.append("Sky retry / review flux")
    if not frame["image"]:
        flags.append("Missing spec2d")
    if not frame["spec"]:
        flags.append("Missing spec1d")
    selected = [t for t, v in frame["traces"].items() if v["used"]]
    if not selected and len(frame["traces"]) > 1:
        flags.append("Multiple traces / no coadd selection")
    for t in selected or frame["traces"]:
        v = frame["traces"][t]
        if (
            not isinstance(v["sn"], (int, float))
            or not np.isfinite(v["sn"])
            or v["sn"] < 5
        ):
            flags.append(t.split("-")[0] + " low or missing S/N")
        if frame["role"] == "Science" and not v["flux"]:
            flags.append(t.split("-")[0] + " counts only")
    return flags


def review(root, day, frames, panels, cache, folder, issues):
    groups = defaultdict(list)
    checks = {}
    combinations = {}
    arc_stems = {}
    stellar_fits = {}
    errors = (
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        AttributeError,
        ArithmeticError,
    )

    def plot(kind, title, inputs, draw, payload, rows=1):
        inputs = (
            *inputs,
            Path(__file__),
            Path(plots.__file__),
            Path(wavelength.__file__),
            Path(phot.__file__),
        )
        item = Diagnostic(title, inputs, draw, payload, rows)
        groups[kind].append(item)
        try:
            return save([item], kind, day, folder)
        except Exception as exc:
            issues.append(f"{title} · {kind} plot unavailable. {exc}")

    for name, f in frames.items():
        flags = initial_flags(f)
        row = checks[name] = dict(flags=flags, extractions=[])
        f["checks"] = row
        f["alternatives"] = []
        title = f"{f['target']} / {Path(name).stem}"
        visit = f["visit"]
        status = (visit or {}).get("status")
        if f["role"] == "Science" and status != "INSIDE":
            title += " / Outside slit" if status == "OUTSIDE" else " / Check slit placement"
        if (
            f["role"] == "Science"
            and visit
            and visit["status"] in ("INSIDE", "OUTSIDE")
        ):
            try:
                key = visit["stem"]
                if key not in stellar_fits:
                    stellar_fits[key] = slit_losses.acquisition_psf(
                        visit, cache, f["raw"].parent
                    )
                loss, profile, paths = slit_losses.estimate(f, stellar_fits[key])
                row["slit_loss"] = loss
                f["loss_plot"] = plot(
                    "SlitLoss",
                    title + " / Observed peak (point-source model)",
                    (*paths, f["raw"]),
                    plots.slit_loss,
                    (loss, profile),
                )
                f["loss_csv"] = (
                    "vacuum_A,DAR_across_arcsec,T_observed_peak,loss_observed_peak,T_centred,T_requested,loss_requested\n"
                    + "".join(
                        f"{w:.0f},{d:.6f},{t:.6f},{l:.6f},{c:.6f},{r:.6f},{1-r:.6f}\n"
                        for w, d, t, l, c, r in zip(
                            loss["wave_A"],
                            loss["dar_as"],
                            loss["transmission"],
                            loss["loss"],
                            loss["centered"],
                            loss["requested_transmission"],
                        )
                    )
                )
            except errors as exc:
                row["slit_loss_error"] = str(exc)
                if status == "INSIDE" and visit.get("wide"):
                    try:
                        proxy = slit_losses.wide_seeing(visit, cache, f["raw"].parent)
                        row["wide_seeing"] = proxy
                    except errors as error:
                        row["wide_seeing_error"] = str(error)
        if f["image"]:
            try:
                path = wavelength.arc_path(root, f["image"])
                arc, data = wavelength.read_arc(path, f["image"])
                row["arc"] = arc
                if arc["rms_px"] > 0.3:
                    flags.append("Arc RMS over 0.30 px")
                if path not in arc_stems:
                    arc_stems[path] = plot(
                        "Arc", path.parent.name, (path,), plots.arc, data, 2
                    )
                    f["arc_plot"] = arc_stems[path]
                row["arc"]["dataset"] = path.parent.name
            except errors as exc:
                flags.append(f"Arc unavailable ({exc})")
        if f["role"] != "Science" or not (f["spec"] and f["image"]):
            continue
        inputs = (f["image"], f["spec"])
        try:
            info, data = wavelength.sky(f)
            row["sky"] = info
            flags.extend(info["flags"])
            f["sky_plot"] = plot(
                "Sky",
                title + " / Sky line residuals",
                inputs,
                plots.sky,
                (info, data),
                2,
            )
        except errors as exc:
            flags.append(f"Sky unavailable ({exc})")
        try:
            profiles, _ = read_profiles(f, [])
        except errors as exc:
            flags.append(f"Spatial profile unavailable ({exc})")
            profiles = []
        selected = [t for t, v in f["traces"].items() if v["used"]]
        for trace in selected or f["traces"]:
            try:
                info, data = extraction(f, trace, profiles)
                row["extractions"].append(info)
                flags.extend(info["flags"])
                stem = plot(
                    "Aperture", title + " / " + trace, inputs, plots.spectra, data
                )
                if stem:
                    f["alternatives"].append((trace, stem))
            except errors as exc:
                flags.append(f"{trace} aperture check unavailable ({exc})")

    for path in sorted((root / "QA" / "host" / day).glob("*.fits")):
        try:
            name = fits.getheader(path)["FILENAME"]
            f = frames.get(name)
            if not f or not f["spec"] or not f["image"] or f["role"] != "Science":
                raise ValueError("No matching science pair")
            info, data = host_trial(path, f)
            checks[name].setdefault("trials", []).append(info)
            checks[name]["flags"].append("Experimental host fit / review only")
            stem = plot(
                "Host",
                f"{f['target']} / {name} / {info['trace']} / Experimental",
                (path, f["spec"], f["image"]),
                plots.spectra,
                data,
            )
            if stem:
                f["alternatives"].append(("Host trial " + path.name, stem))
        except errors as exc:
            issues.append(f"{path.name} · Host trial withheld. {exc}")

    for panel in panels:
        if panel["extension"] != 1:
            continue
        path = panel["path"]
        inputs = (path, *(frames[k]["spec"] for k, _ in panel["members"]))
        title = panel["title"]
        info = combinations[
            str(path.relative_to(root) if path.is_relative_to(root) else path)
        ] = {}
        try:
            panel["comparison"] = plot(
                "Coadd", title, inputs, plots.spectra, compare_members(panel, frames)
            )
        except errors as exc:
            issues.append(f"{path.name} · Member comparison unavailable. {exc}")
        try:
            result, payload, source = photometry(panel, frames, cache)
            # The comparison measures the combined spectrum, not its individual inputs.
            info["photometry"] = result
            panel["photo"] = result
            panel["photo_plot"] = plot(
                "Photometry",
                title,
                (*inputs, source if source.exists() else None),
                plots.photometry,
                payload,
            )
            if result["flags"] and result["status"] not in ("outside_slit", "identity_unverified"):
                issues.append(
                    f"{path.name} · ZTF review · " + ", ".join(result["flags"]).replace("_", " ")
                )
        except errors as exc:
            info["photometry_error"] = str(exc)
            issues.append(f"{path.name} · ZTF comparison unavailable. {exc}")
    collages = {}
    for kind, group in groups.items():
        try:
            collages[kind] = save(group, kind + "Collage", day, folder)
        except Exception as exc:
            issues.append(f"{kind} collage unavailable. {exc}")
    for row in checks.values():
        row["flags"] = list(dict.fromkeys(row["flags"]))
    return dict(exposures=checks, coadds=combinations), collages
