"""Measure independent trace diagnostics from a verified ALFOSC pair."""

import json
import numpy as np
from astropy.io import fits
from . import (
    calibration,
    clear_sky,
    search,
    geometry,
    review,
    comparison,
    companion,
    contamination,
    halpha,
    emission,
    slit,
    display,
    GROUPS,
)

if __package__ == "trace_review":
    from host_lines.alfosc import detector
    from host_lines.nightly import digest
    from host_lines.spatial import line_profile
else:
    from ..host_lines.alfosc import detector
    from ..host_lines.nightly import digest
    from ..host_lines.spatial import line_profile


def load(frame, trace):
    spec, image = frame["spec"], frame["image"]
    a, meta = detector(spec, image, trace)
    rows = slice(meta["first_row"], meta["first_row"] + len(a["trace"]))
    with fits.open(spec) as one, fits.open(image) as two:
        meta["velocity_type"] = two["DET01-SCIIMG"].header["VEL_TYPE"]
        meta["spatial_fwhm_px"] = float(one[trace].header["FWHM"])
        meta["box_radius_px"] = float(one[trace].header["BOX_R_PIX"])
        other = [
            (
                o.data["TRACE_SPAT"][rows].astype(float),
                float(o.header["FWHM"]),
                float(o.header["BOX_R_PIX"]),
            )
            for o in one
            if o.name.startswith("SPAT")
            and o.name != trace
            and o.header["DET"] == "DET01"
        ]
        bits = two["DET01-BPMMASK"].header
        if bits.get("BIT01") != "CR" or not meta["extract_bit"]:
            raise ValueError("Unexpected mask definitions")
        a["response"] = np.zeros(len(a["trace"]), bool)
        if "BOX_FLAM" in one[trace].columns.names:
            a["response"] = np.isfinite(companion.response(one[trace].data[rows])[1])
    return a, meta, other


def captured(frame, inputs, rows):
    folder = frame["image"].parent / "reduction-evidence"
    manifest = folder / "capture.json"
    if not manifest.exists():
        return {}
    m = json.loads(manifest.read_text())
    if m["products"].get(frame["image"].name) != inputs["image"]:
        raise ValueError("Capture parent changed")
    passes = [p for p in m["passes"] if p["raw"] == frame["raw"].name]
    out = {}
    for i, p in enumerate(passes):
        file = folder / p["file"]
        if digest(file) != p["sha256"] or p["raw_sha256"] != inputs["raw"]:
            raise ValueError("Capture hash mismatch")
        with np.load(file, allow_pickle=False) as data:
            out[f"sky_input_{i}"] = data["sky_input"][rows]
            out[f"cosmic_{i}"] = data["cosmic"][rows]
    return out


def spatial(a, e, z, lsf, samples):
    """Native spatial integrals with masks and bracketing sidebands."""
    w = e["wave_vacuum"]
    mask = (a["mask"] == 0) & clear_sky(a["wave"]) & (a["ivar"] > 0)
    var = np.divide(1, a["ivar"], out=np.full_like(a["data"], np.nan), where=mask)
    centers = {k: np.array(v[0]) * (1 + z) for k, v in GROUPS.items()}
    exclusions = [(c, 1.35 * lsf) for arr in centers.values() for c in arr]
    exclusions += [(6365.54 * (1 + z), 1.35 * lsf)]
    records = []
    for group, lines in centers.items():
        anchor = float(lines[1] if group in ("Halpha_NII", "OIII") else np.mean(lines))
        if not w.min() + 60 < anchor < w.max() - 60:
            continue
        region = abs(w - anchor) < 245
        mid = float(np.median(a["trace"][region]))
        cols = np.flatnonzero(abs(np.arange(a["wave"].shape[1]) - mid) <= 30)
        ix = np.ix_(region, cols)
        distance = max(abs(lines - anchor))
        bands = {"blend": (0, distance + 0.85 * lsf)}
        if group == "Halpha_NII":
            bands.update(blue=(-66, 27), red=(66, 27), core=(0, 0.5 * lsf))
        row = dict(
            group=group, center=anchor, components=lines.tolist(), valid_columns={}
        )
        for mode, im in [("pre", a["data"]), ("post", a["data"] - a["sky"])]:
            for name, (offset, half) in bands.items():
                key = f"{group}_{mode}_{name}"
                result = line_profile(
                    im[ix],
                    a["wave"][ix],
                    var[ix],
                    mask[ix],
                    center=anchor + offset,
                    line_halfwidth=half,
                    sideband_inner=(
                        100 + abs(offset)
                        if group == "Halpha_NII"
                        else distance + 1.6 * lsf
                    ),
                    sideband_outer=240 if group == "Halpha_NII" else 130,
                    exclusions=exclusions,
                )
                # Refuse partial wing/continuum windows at detector edges.
                for field in (
                    "profile",
                    "profile_variance",
                    "continuum",
                    "continuum_variance",
                    "sideband_mask",
                    "flags",
                    "side_samples",
                    "line_mask",
                ):
                    samples[key + "_" + field] = result[field]
                row["valid_columns"][mode + "_" + name] = int(
                    np.isfinite(result["profile"]).sum()
                )
        samples[group + "_offset"] = cols - mid
        samples[group + "_rows"] = region
        samples[group + "_cols"] = cols
        records.append(row)
    return records


def followup(a, e, r, samples, other, host, lsf_w, lsf_values):
    w = e["wave_vacuum"]
    fw = r["arc_fwhm_A"]
    weak = review.review_lines(e, fw)
    r["weak"] = weak
    trials = {k: search.sum_trace_aperture(e, k) for k in (6, 10, 20)}
    r["preview"] = {}
    for k, t in trials.items():
        preview = display.aperture_preview(a, e, k, extract_bit=r["extract_bit"])
        samples.update({f"r{k}_preview_{field}": v for field, v in preview.items()})
        r["preview"][str(k)] = dict(
            rectified=int(np.isfinite(t["counts"]).sum()),
            native_full=int(preview["full_mask"].sum()),
            extract_only=int(preview["extract_only"].sum()),
            missing=int((~preview["native"]).sum()),
        )
        for key in ("counts", "sigma", "aperture_pixels", "expected_aperture_pixels"):
            samples[f"r{k}_{key}"] = t[key]
    for hypothesis in weak["hypotheses"]:
        hypothesis["fixed_seed"] = {}
        for k, t in trials.items():
            hypothesis["fixed_seed"][str(k)] = {
                name: search.fit_group(
                    w,
                    np.where(clear_sky(w), t["counts"], np.nan),
                    t["sigma"],
                    hypothesis["z_hypothesis"],
                    name,
                    fw,
                )
                for name in hypothesis["weak_spatially_coherent_groups"]
            }
    hypotheses = comparison.line_hypotheses(trials[10], fw)
    if not hypotheses:
        hypotheses = comparison.line_hypotheses(trials[20], fw)
    r["hypotheses"] = hypotheses
    z = host["spectral"]["z"]
    basis = "Provisional system"
    if z is None:
        fit = host.get("display_fit") or {}
        if (inputs_z := r["inputs"].get("peer_z")) is not None:
            z = inputs_z
            basis = "Other exposure seed"
        elif (
            host["display"] == "trial"
            and host["mask_trial"]["spectral"]["z"] is not None
        ):
            z = host["mask_trial"]["spectral"]["z"]
            basis = "Extraction-mask trial seed"
        elif host["display"] == "primary" and fit.get("halpha_snr", 0) >= 5:
            z = fit["z"]
            basis = "Rejected blend seed"
        elif hypotheses:
            z = hypotheses[0]["z_halpha_hypothesis"]
            basis = "Single-feature seed"
    r.update(
        seed=z,
        basis=basis,
        comparison=dict(reason="No full-mask Hα hypothesis"),
        groups=[],
    )
    if z is None:
        r.update(
            basis="No usable seed",
            broad=dict(status="unavailable", reason="No conditional redshift"),
        )
        return
    local = lsf_values[abs(lsf_w - 6564.61 * (1 + z)) < 350]
    lsf = float(np.median(local)) if len(local) >= 3 else fw
    r.update(
        lsf_A=lsf, local_arc_samples=len(local), groups=spatial(a, e, z, lsf, samples)
    )
    r["emission"] = emission.measure(e, r, samples)
    morphology = r
    beta = host.get("point", {}).get("beta")
    proxy = r["inputs"].get("wide_seeing")
    if proxy and not r.get("seeing_px") and not r["placement"]:
        morphology = dict(r, seeing_px=proxy["fwhm_px"])
        beta = proxy["beta"]
    r["slit"] = slit.measure(a, morphology, samples, beta=beta)
    if morphology is not r:
        r["slit"]["proxy"] = "Binned wide acquisition"
    # A trial-only seed may locate a diagnostic window but cannot qualify a pair.
    if hypotheses and basis != "Extraction-mask trial seed":
        try:
            if (
                len(hypotheses) > 1
                and hypotheses[1]["score"] >= 0.7 * hypotheses[0]["score"]
            ):
                raise ValueError("Comparable Hα hypotheses")
            candidate = min(hypotheses, key=lambda c: abs(c["z_halpha_hypothesis"] - z))
            if abs(candidate["z_halpha_hypothesis"] - z) > 0.0015:
                raise ValueError("Inconsistent line identity")
            # Recheck the conditional full-mask hypothesis over the entire
            # +/-20 spatial range before deciding whether a pair exists.
            check = search.spatial_line_check(
                e,
                dict(
                    groups=[
                        dict(
                            group="Halpha_NII",
                            observed_vacuum_angstrom=(halpha.REST * (1 + z)).tolist(),
                        )
                    ],
                    consistent_groups=["Halpha_NII"],
                ),
                fw,
                secondary=True,
            )
            candidate = dict(candidate, spatial=check)
            if check["groups"]:
                r["peak_offset_px"] = float(
                    check["groups"][0]["peak_spatial_pixel"]
                    - np.median(e["trace"][abs(w - 6564.61 * (1 + z)) < 35])
                )
            seeing = r.get("seeing_px") or r["spatial_fwhm_px"]
            width = int(np.ceil(max(1.5 / r["scale_as"], 1.2 * seeing)))
            geom = comparison.choose_geometry(
                e,
                candidate,
                width=width,
                guard=int(np.ceil(max(5 / r["scale_as"], 3 * seeing))),
                neighbours=[(tr, max(1.5 * fw0, rad)) for tr, fw0, rad in other],
            )
            result, pair, cross, bg, curves = comparison.compare_selected(
                e, geom, z, lsf
            )
            r["comparison"] = dict(
                result, geometry=geom, reason="Conditional observed widths"
            )
            samples.update(pair_cross=cross, pair_background=bg)
            for i, sp in enumerate(pair):
                for key, val in sp.items():
                    samples[f"pair_{i}_{key}"] = val
                for key, val in curves[i].items():
                    samples[f"pair_fit_{i}_{key}"] = val
        except ValueError as exc:
            r["comparison"] = dict(reason=str(exc))
    # Off-trace control apertures on both sides. Never silently reinstate flags.
    pool = []
    for shift in range(-150, 151, 22):
        if (
            abs(shift) < 50
            or min(a["trace"]) + shift < 10
            or max(a["trace"]) + shift >= a["data"].shape[1] - 10
        ):
            continue
        if any(
            np.min(abs(a["trace"] + shift - tr)) < 10 + max(1.5 * wid, rad)
            for tr, wid, rad in other
        ):
            continue
        t = search.sum_trace_aperture(dict(e, trace=e["trace"] + shift), 10)
        pool.append(t["counts"])
    r["broad_trials"] = {}
    seeing_radius = max(
        3, min(20, round(1.5 * (r.get("seeing_px") or r["spatial_fwhm_px"])))
    )
    trials[seeing_radius] = search.sum_trace_aperture(e, seeing_radius)
    r["seeing_radius_px"] = seeing_radius
    for name, k, shift, kwargs in [
        ("nominal", 10, 0, dict(draws=200, residuals=pool)),
        ("small", 6, 0, {}),
        ("seeing", seeing_radius, 0, {}),
        ("wide", 20, 0, {}),
        ("left", 10, -2, {}),
        ("right", 10, 2, {}),
        ("curved", 10, 0, dict(degree=2)),
        ("absorption", 10, 0, dict(absorption=True)),
        ("short", 10, 0, dict(window=188)),
        ("fixed40", 10, 0, dict(widths=(40.0,))),
        ("saved_sky", 10, 0, {}),
    ]:
        t = trials[k]
        if shift:
            t = search.sum_trace_aperture(dict(e, trace=e["trace"] + shift), k)
        if name == "saved_sky":
            t = search.sum_trace_aperture(
                dict(
                    e,
                    rectified_sky_subtracted=samples["post"],
                    sky_variance=np.zeros_like(w),
                ),
                k,
            )
        result, curves = halpha.compare(w, t["counts"], t["sigma"], z, lsf, **kwargs)
        r["broad_trials"][name] = result
        if name == "fixed40":
            samples.update({"fixed40_" + k: v for k, v in curves.items()})
        if name == "nominal":
            samples.update(curves)
            r["broad"] = result
    if r["broad"]["status"] != "inconclusive":
        if basis != "Provisional system" or r["placement"] or len(local) < 3:
            r["broad"].update(
                status="inconclusive", reason="Seed, placement or resolution uncertain"
            )
    r["broad"]["summary"] = halpha.explain(r["broad"])
    r["broad"]["validation"] = halpha.validate_trials(r["broad_trials"])
    if basis == "Extraction-mask trial seed" and r["extract_bit"]:
        relaxed = dict(a, mask=np.where(a["mask"] == 256, 0, a["mask"]))
        t = search.extract_2d_line_spectrum(relaxed, radius=10)
        samples.update(trial_counts=t["counts"], trial_sigma=t["sigma"])
        for name, opts in [
            ("EXTRACT_only", {}),
            ("EXTRACT_fixed40", dict(widths=(40.0,))),
        ]:
            result, curves = halpha.compare(w, t["counts"], t["sigma"], z, lsf, **opts)
            r["broad_trials"][name] = result
            samples.update({name + "_" + k: v for k, v in curves.items()})


def measure(frame, folder, inputs, arc):
    host = frame["lines"]["record"]
    a, r, other = load(frame, host["trace"])
    r.update(
        inputs=inputs,
        placement=host["placement"],
        accepted_redshift=None,
        physical_origin="unconfirmed",
        seeing_px=host.get("point", {}).get("fwhm_px"),
        reference_frame="topocentric vacuum",
        variance="Diagonal detector variance, no interpolation or fitted sky covariance across rows",
    )
    e = search.extract_2d_line_spectrum(a)
    w = e["wave_vacuum"]
    start = r["first_row"]
    rows = slice(start, start + len(w))
    support = (a["mask"] == 0) & (a["ivar"] > 0)
    fw = r["spatial_fwhm_px"]
    with fits.open(frame["spec"]) as hd:
        d=hd[r["trace"]].data[rows]
        valid=d["OPT_MASK"].astype(bool)
        variance=d["OPT_COUNTS_IVAR"]
        reasons=np.full(len(w),"",dtype="U80")
        reasons[~valid]="Extraction mask"
        reasons[(variance<=0)|~np.isfinite(variance)]="Invalid variance"
        dx=abs(np.arange(a["mask"].shape[1])-a["trace"][:,None])
        for bit,label in [(256,"EXTRACT"),(2,"Cosmic ray")]:
            hit=(((a["mask"] & bit)!=0)&(dx<=3)).any(1)
            reasons[hit & (reasons!="")]=label+" near trace"
        gaps=[]
        for group in np.split(np.arange(len(w)),np.flatnonzero(reasons[1:]!=reasons[:-1])+1):
            if reasons[group[0]]:
                gaps.append(dict(lo=float(w[group[0]]),hi=float(w[group[-1]]),reason=str(reasons[group[0]])))
        r["gaps"]=gaps
    r["contrast"] = geometry.trace_evidence(
        a["data"], a["ivar"], a["trace"], fw, support=support
    )
    try:
        _, r["growth"] = geometry.measured_aperture(
            a["data"] - a["sky"],
            np.where(support, a["ivar"], 0),
            a["trace"],
            fw,
            neighbours=other,
        )
    except ValueError as exc:
        r["growth"] = dict(reason=str(exc))
    pre = e["rectified_sky_subtracted"] + e["sky"][:, None]
    post = search.extract_2d_line_spectrum(dict(a, data=a["data"] - a["sky"]))
    samples = dict(
        w=w,
        pre=pre,
        post=post["rectified_sky_subtracted"] + post["sky"][:, None],
        mask=a["mask"],
        native_wave=a["wave"],
        trace=a["trace"],
        response=a["response"],
        variance=e["rectified_variance"],
    )
    samples["arc_support"] = np.zeros(
        len(fits.getdata(frame["spec"], r["trace"])), bool
    )
    samples["arc_support"][rows] = True
    r.update(
        cr_pixels=int(np.sum((a["mask"] & 2) > 0)),
        extract_pixels=int(np.sum((a["mask"] & 256) > 0)),
        response_rows=int(a["response"].sum()),
        rows=len(w),
        neighbours=[],
    )
    for i, (tr, fw0, rad) in enumerate(other):
        samples[f"other{i}"] = tr
        r["neighbours"].append(dict(radius=rad, fwhm=fw0))
    try:
        masks = captured(frame, inputs, rows)
        samples.update(masks)
        r["sky_passes"] = len(masks) // 2
    except (OSError, ValueError, KeyError) as exc:
        r.update(capture_error=str(exc), sky_passes=0)
    if r["sky_passes"]:
        r["initial_cr_pixels"] = int(samples["cosmic_0"].sum())
    x = np.arange(a["data"].shape[1])
    sky = np.isfinite(pre) & (abs(x - a["trace"][:, None]) > 40)
    for tr, wid, rad in other:
        sky &= abs(x - tr[:, None]) > max(rad, 2 * wid)
    for sign, side in [(-1, "left"), (1, "right")]:
        good = sky & ((x - a["trace"][:, None]) * sign > 0)
        samples[side] = np.ma.median(np.ma.masked_array(pre, ~good), axis=1).filled(
            np.nan
        )
    r["sky_correlation"] = geometry.correlations(w, samples["left"], samples["right"])
    try:
        r["arc"], lsf_w, lsf_values = geometry.arc_checks(arc, frame["image"], w, start)
    except (KeyError, ValueError, OSError, IndexError) as exc:
        r["arc"] = dict(reason=str(exc))
        lsf_w = lsf_values = np.array([])
    samples.update(lsf_wave=lsf_w, lsf_values=lsf_values)
    followup(a, e, r, samples, other, host, lsf_w, lsf_values)
    contamination.measure(a,e,r,samples,host)
    if "point" in host:
        h = fits.getheader(frame["lines"]["folder"] / "Point.fits", "POINT")
        r["point_recovery"] = [h[f"INJ{i}"] for i in [85, 100, 115]]
    if a["response"].any():
        try:
            r["companion"] = companion.export(
                a, r, frame["spec"], folder / "Flux2D.fits", inputs
            )
        except (ValueError, KeyError) as exc:
            r["companion_error"] = str(exc)
    return r, samples
