# Adapted from EFOSpec eb51ee7 for NOT/ALFOSC.
"""Conditional Halpha comparisons, triggered by localized off-trace 2D emission.

This diagnostic never promotes a redshift, changes extraction recipes or writes
accepted products. A single-line Halpha hypothesis remains explicitly conditional.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from . import GROUPS, TERRESTRIAL_WINDOWS, fit_group, spatial_line_check


def line_hypotheses(extracted, fwhm):
    """Find Halpha hypotheses from the spectrum alone, without a catalogue prior.

    Masked bands cannot seed a hypothesis. Supplemental fits in those bands are
    labelled contaminated and NEVER enter the primary three-group redshift gate.
    """
    w, f, e = [
        np.asarray(extracted[k], float) for k in ("wave_vacuum", "counts", "sigma")
    ]
    blocked = np.zeros(len(w), bool)
    for lo, hi in TERRESTRIAL_WINDOWS:
        blocked |= (w > lo) & (w < hi)
    good = np.isfinite(f) & np.isfinite(e) & (e > 0) & ~blocked
    if good.sum() < 100:
        return []
    filled = np.interp(w, w[good], f[good])
    error = np.interp(w, w[good], e[good])
    kernel = max(1.0, fwhm / 2.355 / np.median(np.diff(w)))
    significance = gaussian_filter1d(
        (filled - median_filter(filled, size=61)) / error, kernel
    )
    significance *= np.sqrt(2 * np.sqrt(np.pi) * kernel)
    significance[~good] = 0
    peaks, _ = find_peaks(
        significance,
        height=5,
        prominence=3,
        distance=max(2, int(fwhm / np.median(np.diff(w)))),
    )
    masked_f, masked_e = f.copy(), e.copy()
    masked_f[blocked] = np.nan
    masked_e[blocked] = np.nan
    candidates = []
    for peak in sorted(peaks, key=lambda p: significance[p], reverse=True)[:12]:
        z = w[peak] / 6564.61 - 1
        if not -0.003 <= z <= 1:
            continue
        ha = fit_group(w, masked_f, masked_e, z, "Halpha_NII", fwhm)
        if ha is None or not ha["detected"]:
            continue
        if any(abs(ha["z"] - c["z_halpha_hypothesis"]) < 0.0015 for c in candidates):
            continue
        z = ha["z"]
        groups = []
        spatial_groups = []
        for name, (rests, _, _) in GROUPS.items():
            centres = np.asarray(rests) * (1 + z)
            contaminated = any(
                np.any((centres + fwhm / 2 > lo) & (centres - fwhm / 2 < hi))
                for lo, hi in TERRESTRIAL_WINDOWS
            )
            primary = fit_group(w, masked_f, masked_e, z, name, fwhm)
            supplemental = (
                fit_group(w, f, e, z, name, fwhm) if contaminated else primary
            )
            r = supplemental
            consistent = bool(r and abs(r["z"] - z) * np.mean(rests) <= 0.35 * fwhm)
            groups.append(
                dict(
                    group=name,
                    terrestrial_overlap=contaminated,
                    primary_detected=bool(primary and primary["detected"]),
                    supplemental_only=contaminated,
                    consistent_with_halpha=consistent,
                    fit=(
                        None
                        if r is None
                        else {
                            k: r[k]
                            for k in (
                                "z",
                                "snr",
                                "delta_chi2",
                                "core_coverage",
                                "width_bound",
                                "fwhm_angstrom",
                            )
                        }
                    ),
                    reason=(
                        "Sky/telluric exclusion overlaps the line core"
                        if contaminated
                        else (
                            "Outside usable coverage"
                            if r is None
                            else (
                                "Passes individual line gate"
                                if primary and primary["detected"]
                                else "Below line significance gate or constrained by fit bounds"
                            )
                        )
                    ),
                )
            )
            # Weaker groups can support a provisional display, never acceptance.
            if (
                consistent
                and r["snr"] >= 3
                and r["delta_chi2"] >= 9
                and not r["width_bound"]
            ):
                spatial_groups.append(r)
        spatial = spatial_line_check(
            extracted,
            dict(
                groups=spatial_groups,
                consistent_groups=[g["group"] for g in spatial_groups],
            ),
            fwhm,
        )
        candidates.append(
            dict(
                z_halpha_hypothesis=z,
                reference_frame="topocentric",
                line_identity="Conditional Halpha + [N II]; not a confirmed redshift",
                catalogue_prior_used=False,
                groups=groups,
                spatial=spatial,
                score=ha["snr"],
                accepted_redshift=None,
            )
        )
    return sorted(candidates, key=lambda c: c["score"], reverse=True)


def choose_geometry(extracted, candidate, *, width=8, guard=25, neighbours=()):
    """Equal boxcars at the trace and a distinct nearby line-emission peak.

    The line peak must lie at least one aperture width from the trace, have
    spatial SNR >=5, and be within the existing +/-20 pixel host search. Sky
    bands flank both apertures with a seeing-dependent guard, preferring 30 pixels/side.
    """
    rows = candidate["spatial"]["groups"]
    ha = next((r for r in rows if r["group"] == "Halpha_NII"), None)
    if ha is None or not np.isfinite(ha["snr"]) or ha["snr"] < 5:
        raise ValueError("No significant localized Halpha-hypothesis emission in 2D")
    w = extracted["wave_vacuum"]
    centre_wave = 6564.61 * (1 + candidate["z_halpha_hypothesis"])
    on = abs(w - centre_wave) < 35
    x = np.asarray(extracted["spatial_pixel"])
    if not on.any():
        raise ValueError("No line coverage")
    trace = float(np.median(extracted["trace"][on]))
    host = float(ha["peak_spatial_pixel"])
    if abs(host - trace) < width:
        alternatives = [
            p
            for p in ha.get("secondary", [])
            if width <= abs(p["peak_spatial_pixel"] - trace) <= 20 and p["snr"] >= 5
        ]
        if len(alternatives) > 1:
            raise ValueError("Multiple distinct nearby peaks")
        if alternatives:
            host = float(alternatives[0]["peak_spatial_pixel"])
    if abs(host - trace) < width or abs(host - trace) > 20:
        raise ValueError("No distinct nearby host feature separated from the trace")
    transient = [
        int(round(trace)) - (width - 1) // 2,
        int(round(trace)) - (width - 1) // 2 + width,
    ]
    nearby = [
        int(round(host)) - (width - 1) // 2,
        int(round(host)) - (width - 1) // 2 + width,
    ]
    ordered = sorted([transient, nearby])
    if ordered[0][1] > ordered[1][0]:
        raise ValueError("Automatic apertures overlap")
    left_end, right_start = ordered[0][0] - guard, ordered[1][1] + guard
    left_width = min(30, left_end - int(x[0]))
    right_width = min(30, int(x[-1]) + 1 - right_start)
    if min(left_width, right_width) < 15:
        raise ValueError("Insufficient bounded two-sided sky support")
    sky = [[left_end - left_width, left_end], [right_start, right_start + right_width]]
    for other, radius in neighbours:
        if np.any((other + radius >= sky[0][0]) & (other - radius < sky[1][1])):
            raise ValueError("Another trace enters the comparison region")
    # Reject extended line emission in the proposed background. A substantial
    # positive residual across either band is not sky even if it is off trace.
    profile = np.asarray(ha["line_profile"])
    baseline = profile[(x < sky[0][1]) | (x >= sky[1][0])]
    noise = 1.4826 * np.median(abs(baseline - np.median(baseline)))
    for lo, hi in sky:
        band = profile[(x >= lo) & (x < hi)]
        if np.median(band) > 3 * max(noise, 1e-12):
            raise ValueError("Localized line emission contaminates a proposed sky band")
    return dict(
        apertures_detector_half_open=[transient, nearby],
        sky_bands_detector_half_open=sky,
        trace_detector=trace,
        peak_detector=host,
        selection="Automatic 2D line peak around saved trace; not user-reviewed",
    )


def _extract(arrays, apertures, sky):
    from .background import extract_pair

    ordered = sorted(apertures)
    specs, cross, bg = extract_pair(arrays, ordered, sky)
    # Fit the same physical samples in both regions and every noise draw.
    # Otherwise a missing variance in the first spectrum silently removes a
    # row from the second only during the shared-sky simulation.
    common = specs[0]["valid"] & specs[1]["valid"] & np.isfinite(cross)
    for spec in specs:
        spec["valid"] = common.copy()
    if apertures[0] != ordered[0]:
        specs.reverse()
    return specs, cross, bg


def compare_selected(arrays, geometry, redshift, lsf_fwhm, *, trials=150):
    """Propagate approximate shared-sky row covariance and test +/-2px shifts."""
    from .regional import fit_profile

    apertures = geometry["apertures_detector_half_open"]
    sky = geometry["sky_bands_detector_half_open"]
    specs, cross, bg = _extract(arrays, apertures, sky)
    settings = dict(redshift=redshift, medium="vacuum", lsf_fwhm=lsf_fwhm)
    fitted = [fit_profile(**s, **settings) for s in specs]
    fits, curves = [f[0] for f in fitted], [f[1] for f in fitted]
    if any(f["at_bound"] for f in fits):
        raise ValueError("Regional profile fit is constrained by a parameter bound")
    rng = np.random.default_rng(42)
    differences = []
    v1, v2 = [s["sigma"] ** 2 for s in specs]
    common = specs[0]["valid"]
    v1, v2 = np.where(common, v1, 1.0), np.where(common, v2, 1.0)
    shared = np.where(common, cross, 0.0)
    for _ in range(trials):
        q1, q2 = rng.normal(size=(2, len(cross)))
        noise = (
            np.sqrt(v1) * q1,
            shared / np.sqrt(v1) * q1
            + np.sqrt(np.maximum(0, v2 - shared**2 / v1)) * q2,
        )
        try:
            ff = [
                fit_profile(**dict(s, flux=s["flux"] + n), **settings)[0]
                for s, n in zip(specs, noise)
            ]
            if not any(f["at_bound"] for f in ff):
                differences.append(
                    ff[0]["observed_fwhm_kms"] - ff[1]["observed_fwhm_kms"]
                )
        except ValueError:
            pass
    if len(differences) < 0.8 * trials:
        raise ValueError("Too few unconstrained noise-trial fits for a width interval")
    sensitivity = []
    for shift in (-2, 2):
        ap = [[a + shift, b + shift] for a, b in apertures]
        try:
            sp, _, _ = _extract(arrays, ap, sky)
            ff = [fit_profile(**s, **settings)[0] for s in sp]
            if any(f["at_bound"] for f in ff):
                raise ValueError("Aperture sensitivity fit at bound")
            sensitivity.append(
                dict(apertures=ap, widths_kms=[f["observed_fwhm_kms"] for f in ff])
            )
        except ValueError as exc:
            sensitivity.append(dict(apertures=ap, error=str(exc)))
    # Only observed widths are reported: nominal grism resolution is not an
    # exposure-specific LSF measurement and cannot establish intrinsic widths.
    for fit in fits:
        fit["intrinsic_fwhm_kms"] = None
    return (
        dict(
            settings=settings,
            fits=fits,
            width_difference_kms=fits[0]["observed_fwhm_kms"]
            - fits[1]["observed_fwhm_kms"],
            correlated_noise_trials=len(differences),
            fitted_common_samples=len(curves[0]["wave"]),
            width_difference_noise_interval_kms=np.percentile(
                differences, [16, 50, 84]
            ).tolist(),
            aperture_sensitivity=sensitivity,
        ),
        specs,
        cross,
        bg,
        curves,
    )
