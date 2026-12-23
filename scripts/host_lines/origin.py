# Adapted from EFOSpec bce179d for NOT/ALFOSC.
"""Native-pixel spatial evidence; never a physical SN/host classification."""

import numpy as np

from .spatial import line_profile

POLICY = dict(
    search_radius_pixels=20.0,
    core_radius_pixels=10.0,
    coincidence_pixels=2.0,
    stability_pixels=2.0,
    minimum_peak_snr=5.0,
    minimum_groups=2,
    minimum_continuum_samples_per_side=4,
)
MESSAGES = {
    "trace_coincident": "Supported line peaks coincide with the selected trace. SN emission and unresolved host emission at the same position remain indistinguishable.",
    "offset_emission": "Supported line peaks are offset from the selected trace. This is spatial evidence, not a confirmed host identification.",
    "mixed_spatial_structure": "Supported groups have different spatial locations; a single origin is not established.",
    "sensitive_geometry": "The spatial result changes with the background or wavelength windows; no stable origin is established.",
    "insufficient_evidence": "Fewer than two line groups have complete, significant and stable spatial evidence.",
    "not_measured": "No unambiguous supported line system is available for this check.",
    "failed": "Spatial-origin diagnostic failed; this is not a nondetection.",
}
LIMITATIONS = [
    "Peak offsets refer to native detector samples and the saved trace, not registered sky positions or subpixel astrometry.",
    "The local continuum is rescaled for shape comparison; it is not an independently measured PSF.",
    "Connected line blends are integrated together; this does not measure isolated component flux ratios.",
    "Errors include pixel variance and linear-continuum coefficient covariance, but omit shared sky and calibration covariance.",
    "Spatial peak S/N uses an outer-column median baseline with approximate diagonal-noise variance; it is not a calibrated global false-positive probability.",
    "No intrinsic spectral width, broad-component detection, host association or SN/host deblending is inferred.",
]


def _groups(record):
    spectral = record["spectral"]
    if (
        spectral.get("status") not in {"candidate", "provisional_wavelength"}
        or spectral.get("z") is None
    ):
        return []
    solutions = spectral.get("solutions", [])
    if len(solutions) != 1:
        return []
    solution = solutions[0]
    consistent = solution.get("consistent_groups", [])
    groups = []
    for saved in solution.get("groups", []):
        g = dict(saved)
        if (
            g.get("group") not in consistent
            or not g.get("detected", g.get("passed", False))
            or g.get("width_bound", g.get("at_bound", False))
            or not np.isfinite(g.get("fwhm_angstrom", np.nan))
            or g["fwhm_angstrom"] <= 0
        ):
            continue
        if (
            "component_snr" not in g
            and g.get("group") == "Halpha_NII"
            and "halpha_snr" in g
        ):
            g["component_snr"] = [
                g["nii6584_snr"] / 3,
                g["halpha_snr"],
                g["nii6584_snr"],
            ]
            g["chi2_reduced"] = g.get("reduced_chi2")
        groups.append(g)
    return groups


def _verdict(lines):
    stable = [r for r in lines if r["status"] == "stable"]
    if len(stable) < POLICY["minimum_groups"]:
        return (
            "sensitive_geometry"
            if any(r["status"] == "sensitive" for r in lines)
            else "insufficient_evidence"
        )
    if any(r["status"] == "sensitive" for r in lines):
        return "sensitive_geometry"
    offsets = np.array([r["peak_offset_pixels"] for r in stable])
    if np.all(abs(offsets) <= POLICY["coincidence_pixels"]):
        return "trace_coincident"
    if (
        np.all(abs(offsets) > POLICY["coincidence_pixels"])
        and np.ptp(offsets) <= POLICY["stability_pixels"]
    ):
        return "offset_emission"
    return "mixed_spatial_structure"


def analyze_origin(record, arrays):
    """Return measurements and native-window packets without modifying inputs.

    Window sizes follow measured observed widths. Four line/continuum window
    choices are repeated before and after the saved sky subtraction. Every
    searched column must retain complete line and bracketing continuum support;
    incomplete profiles never become a no-host conclusion.
    """
    result = dict(
        schema_version=1,
        physical_origin="unconfirmed",
        accepted_redshift=None,
        wavelength_medium="vacuum",
        reference_frame="topocentric",
        policy=dict(POLICY),
        limitations=list(LIMITATIONS),
        lines=[],
        status="not_measured",
    )
    groups = _groups(record)
    if not groups:
        result["reason"] = MESSAGES[result["status"]]
        return result, {}
    from .search import GROUPS, TERRESTRIAL_WINDOWS

    data, wave, variance_input, mask = [
        np.asarray(arrays[k]) for k in ("data", "wave", "ivar", "mask")
    ]
    sky = np.asarray(arrays["sky"])
    trace = np.asarray(arrays["trace"])
    if (
        data.ndim != 2
        or any(v.shape != data.shape for v in (wave, variance_input, mask, sky))
        or trace.shape != (len(data),)
    ):
        raise ValueError("Spatial-origin detector geometry mismatch")
    if not np.isfinite(trace).all():
        raise ValueError("Nonfinite saved trace")
    good = (mask == 0) & ~np.asarray(
        arrays.get("processed_bad_pixels", np.zeros_like(mask, bool))
    )
    good &= np.asarray(arrays.get("sky_valid_rows", np.ones(len(data), bool)))[:, None]
    variance = np.divide(
        1.0, variance_input, out=np.full(data.shape, np.nan), where=variance_input > 0
    )
    x = np.arange(data.shape[1])
    rowwave = np.array([np.interp(t, x, w) for t, w in zip(trace, wave)])
    z = float(record["spectral"]["z"])
    result["empirical_line_redshift"] = z
    result["wavelength_validated"] = record["spectral"].get(
        "wavelength_validated", False
    )
    result["wavelength_warnings"] = record["spectral"].get("wavelength_warnings", [])
    # Exclude neighbouring known groups using measured widths, not a target's
    # hard-coded redshift, detector position or nominal instrumental resolution.
    widths = {g["group"]: g["fwhm_angstrom"] for g in groups}
    typical = float(np.median(list(widths.values())))
    exclusions = [
        (float(w * (1 + z)), 1.3 * widths.get(name, typical))
        for name, (rests, _, _) in GROUPS.items()
        for w in rests
    ]
    for lo, hi in TERRESTRIAL_WINDOWS:
        good &= (wave <= lo) | (wave >= hi)
    result["continuum_exclusions_vacuum_angstrom"] = exclusions
    packets = {}
    for group in groups:
        name = group["group"]
        fw = float(group["fwhm_angstrom"])
        centres = np.asarray(group["observed_vacuum_angstrom"])
        strongest = int(np.argmax(group.get("component_snr", np.ones(len(centres)))))
        center = float(centres[strongest])
        connected = [center]
        for _ in centres:
            connected = [
                c for c in centres if any(abs(c - v) <= 2.4 * fw for v in connected)
            ]
        blend = max(abs(np.asarray(connected) - center))
        halves = [float(blend + 0.9 * fw), float(blend + 1.2 * fw)]
        inner = max(35.0, halves[-1] + fw)
        outers = [max(90.0, inner + 3 * fw), max(110.0, inner + 4 * fw)]
        nearline = abs(rowwave - center) < max(fw, 15.0)
        if not nearline.any():
            result["lines"].append(
                dict(
                    group=name,
                    status="unavailable",
                    reason="No native wavelength coverage",
                    trials=[],
                )
            )
            continue
        anchor = float(np.median(trace[nearline]))
        cols = np.flatnonzero(abs(x - anchor) <= 30)
        rows = np.flatnonzero(
            np.any(abs(wave[:, cols] - center) < outers[-1] + 10, axis=1)
        )
        ix = np.ix_(rows, cols)
        offset = cols - anchor
        trials = []
        for mode, image in [("before_sky", data), ("saved_sky", data - sky)]:
            for hi, half in enumerate(halves):
                for oi, outer in enumerate(outers):
                    fit = line_profile(
                        image[ix],
                        wave[ix],
                        variance[ix],
                        good[ix],
                        center=center,
                        sideband_inner=inner,
                        sideband_outer=outer,
                        line_halfwidth=half,
                        exclusions=exclusions,
                        min_per_side=POLICY["minimum_continuum_samples_per_side"],
                    )
                    selected = abs(offset) <= POLICY["search_radius_pixels"]
                    ok = fit["flags"] == "OK"
                    complete = bool(selected.sum() >= 39 and np.all(ok[selected]))
                    outer_columns = ok & (abs(offset) >= 25)
                    outer_support = [
                        int(np.sum(outer_columns & (offset < 0))),
                        int(np.sum(outer_columns & (offset > 0))),
                    ]
                    baseline = (
                        float(np.median(fit["profile"][outer_columns]))
                        if outer_columns.any()
                        else 0.0
                    )
                    baseline_var = (
                        float(
                            np.pi
                            / 2
                            * np.sum(fit["profile_variance"][outer_columns])
                            / outer_columns.sum() ** 2
                        )
                        if outer_columns.any()
                        else 0.0
                    )
                    available = np.flatnonzero(ok & selected)
                    peak = (
                        int(available[np.argmax(fit["profile"][available])])
                        if len(available)
                        else None
                    )
                    snr = (
                        float(
                            (fit["profile"][peak] - baseline)
                            / np.sqrt(fit["profile_variance"][peak] + baseline_var)
                        )
                        if peak is not None
                        else None
                    )
                    key = f"{name}_{mode}_{hi}_{oi}"
                    packets[key] = dict(
                        fit,
                        offset=offset,
                        wave_vacuum=wave[ix],
                        trace_offsets=trace[rows] - anchor,
                        center_vacuum_angstrom=center,
                    )
                    trials.append(
                        dict(
                            arrays_key=key,
                            background=mode,
                            line_halfwidth_A=half,
                            sideband_inner_A=inner,
                            sideband_outer_A=outers[oi],
                            complete=complete,
                            outer_spatial_baseline=baseline,
                            outer_spatial_support=outer_support,
                            invalid_search_columns=int(np.sum(selected & ~ok)),
                            minimum_side_samples=(
                                fit["side_samples"][selected].min(axis=0).tolist()
                                if selected.any()
                                else [0, 0]
                            ),
                            peak_offset_pixels=(
                                float(offset[peak]) if peak is not None else None
                            ),
                            peak_snr=snr,
                            supported=bool(
                                complete
                                and min(outer_support) >= 4
                                and snr is not None
                                and snr >= POLICY["minimum_peak_snr"]
                            ),
                        )
                    )
        supported = [t for t in trials if t["supported"]]
        status = "unavailable"
        if len(supported) == len(trials):
            status = (
                "stable"
                if np.ptp([t["peak_offset_pixels"] for t in trials])
                <= POLICY["stability_pixels"]
                else "sensitive"
            )
        elif supported:
            status = (
                "sensitive" if all(t["complete"] for t in trials) else "unavailable"
            )
        result["lines"].append(
            dict(
                group=name,
                status=status,
                center_vacuum_angstrom=center,
                peak_offset_pixels=(
                    float(np.median([t["peak_offset_pixels"] for t in supported]))
                    if supported
                    else None
                ),
                peak_definition="Brightest supported native spatial sample; not a fitted centroid",
                observed_spectral_fwhm_A=fw,
                spectral_fit_reduced_chi2=group.get("chi2_reduced"),
                trials=trials,
            )
        )
    result["status"] = _verdict(result["lines"])
    result["reason"] = MESSAGES[result["status"]]
    return result, packets
