# Adapted from EFOSpec bce179d for NOT/ALFOSC.
"""Provisional single-complex redshifts with explicit [N II] evidence gates."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf
from .search import TERRESTRIAL_WINDOWS, spatial_line_check
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks


def pixel_edges(wave):
    wave = np.asarray(wave, float)
    if (
        wave.ndim != 1
        or len(wave) < 2
        or not np.isfinite(wave).all()
        or np.any(np.diff(wave) <= 0)
    ):
        raise ValueError(
            "line fit requires a finite increasing one-dimensional wavelength grid"
        )
    mid = (wave[1:] + wave[:-1]) / 2
    return np.r_[wave[0] - (mid[0] - wave[0]), mid, wave[-1] + (wave[-1] - mid[-1])]


COMPLEX_RULES = dict(
    nii_ratio=3.0,
    minimum_halpha_snr=5.0,
    minimum_nii6584_snr=5.0,
    minimum_delta_chi2_over_halpha_only=30.0,
    maximum_reduced_chi2=3.0,
    requires_localized_emission=True,
    requires_distinct_spatial_component=False,
    status="provisional candidate only; host association unconfirmed",
)


def fit_complex(wave, flux, error, z0, fwhm):
    """Pixel-integrated common-velocity Halpha/[N II], F6584/F6548 fixed to 3.

    Compare against a separately optimized Halpha-only model. This is a local
    identification test, not a calibrated global false-positive probability.
    """
    wave, flux, error = [np.asarray(a, float) for a in (wave, flux, error)]
    rest = np.array([6549.86, 6564.61, 6585.27])
    centre = rest[1] * (1 + z0)
    edges = pixel_edges(wave)
    region = abs(wave - centre) < max(130.0, 4 * fwhm)
    good = region & np.isfinite(flux) & np.isfinite(error) & (error > 0)
    for lo, hi in TERRESTRIAL_WINDOWS:
        good &= ~((wave > lo) & (wave < hi))
    # All three cores, not just Halpha, need usable unmasked coverage.
    for c in rest * (1 + z0):
        core = abs(wave - c) < fwhm / 2
        if core.sum() < 2 or np.sum(good & core) < 0.8 * core.sum():
            raise ValueError("Masked or missing Halpha/[N II] core")
    if good.sum() < 30 or centre - 130 < wave.min() or centre + 130 > wave.max():
        raise ValueError("Insufficient blend and continuum coverage")
    w = wave[good]
    lo = edges[:-1][good]
    hi = edges[1:][good]
    scale = np.median(error[good])
    y = flux[good] / scale
    e = error[good] / scale
    x = (w - centre) / 130
    step = np.median(np.diff(wave))

    def profiles(z, sigma):
        c = rest * (1 + z)
        return (
            0.5
            * (
                erf((hi[:, None] - c) / (2**0.5 * sigma))
                - erf((lo[:, None] - c) / (2**0.5 * sigma))
            )
            / (hi - lo)[:, None]
        )

    def model(p):
        return profiles(p[0], p[1]) @ np.array([p[3] / 3, p[2], p[3]]) + p[4] + p[5] * x

    def null(p):
        return profiles(p[0], p[1])[:, 1] * p[2] + p[3] + p[4] * x

    continuum = np.median(y)
    amp = max(np.max(y) - continuum, 1) * fwhm
    lower = [z0 - 0.002, max(step / 2, 1.0), 0, 0, -np.inf, -np.inf]
    upper = [z0 + 0.002, fwhm, np.inf, np.inf, np.inf, np.inf]
    fit = least_squares(
        lambda p: (model(p) - y) / e,
        [z0, fwhm / 2.355, amp, amp / 3, continuum, 0],
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=2000,
    )
    nullfit = least_squares(
        lambda p: (null(p) - y) / e,
        [z0, fwhm / 2.355, amp, continuum, 0],
        bounds=(
            [lower[i] for i in (0, 1, 2, 4, 5)],
            [upper[i] for i in (0, 1, 2, 4, 5)],
        ),
        x_scale="jac",
        max_nfev=2000,
    )
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    if not fit.success or not nullfit.success or singular[-1] < singular[0] * 1e-9:
        raise ValueError("Unconstrained complex fit")
    chi2 = float(fit.fun @ fit.fun / (len(y) - len(fit.x)))
    cov = np.linalg.inv(fit.jac.T @ fit.jac) * max(1.0, chi2)
    uncertainties = np.sqrt(np.diag(cov))
    delta = float(nullfit.fun @ nullfit.fun - fit.fun @ fit.fun)
    ha_snr = float(fit.x[2] / uncertainties[2])
    nii_snr = float(fit.x[3] / uncertainties[3])
    bounded = bool(
        np.any(fit.active_mask)
        or abs(fit.x[0] - z0) > 0.0019
        or fit.x[1] < lower[1] * 1.02
        or fit.x[1] > upper[1] * 0.98
    )
    passed = (
        ha_snr >= COMPLEX_RULES["minimum_halpha_snr"]
        and nii_snr >= COMPLEX_RULES["minimum_nii6584_snr"]
        and delta >= COMPLEX_RULES["minimum_delta_chi2_over_halpha_only"]
        and not bounded
        and chi2 <= COMPLEX_RULES["maximum_reduced_chi2"]
        and -0.003 <= fit.x[0] <= 1
        and fit.x[1] * 2.355 >= fwhm * 0.5
    )
    for c in rest * (1 + fit.x[0]):
        core = abs(wave - c) < fwhm / 2
        if core.sum() < 2 or np.sum(good & core) < 0.8 * core.sum():
            raise ValueError("Masked fitted Halpha/[N II] core")
    return dict(
        passed=bool(passed),
        z=float(fit.x[0]),
        z_stat_error=float(uncertainties[0]),
        halpha_snr=ha_snr,
        nii6584_snr=nii_snr,
        delta_chi2_over_halpha_only=delta,
        reduced_chi2=chi2,
        at_bound=bounded,
        fwhm_angstrom=float(fit.x[1] * 2.35482),
        nii_ratio_6584_to_6548=3.0,
        wavelength_medium="vacuum",
        reference_frame="topocentric",
        observed_vacuum_angstrom=(rest * (1 + fit.x[0])).tolist(),
        wave=w.tolist(),
        counts=(y * scale).tolist(),
        sigma=(e * scale).tolist(),
        model=(model(fit.x) * scale).tolist(),
        uncertainty_scope="Local covariance conditional on identity, common width and fixed 3:1 ratio; excludes wavelength and model systematics",
    )


def localized_complex(extracted, candidate):
    """Require 2D line excess, without requiring separation from the SN trace.

    Pair extraction has a different contract and still requires two distinct
    spatial apertures. This check neither extracts a pair nor identifies a host.
    """
    ha = next(
        (r for r in candidate["spatial"]["groups"] if r["group"] == "Halpha_NII"), None
    )
    if ha is None or ha["snr"] < 5:
        raise ValueError("No significant localized Halpha-hypothesis emission in 2D")
    wave = extracted["wave_vacuum"]
    on = abs(wave - 6564.61 * (1 + candidate["z_halpha_hypothesis"])) < 35
    if not np.any(on):
        raise ValueError("Halpha outside wavelength coverage")
    trace = float(np.median(extracted["trace"][on]) + extracted["spatial_pixel"][0])
    offset = float(ha["peak_spatial_pixel"] - trace)
    if abs(offset) > extracted["aperture_radius_pixels"]:
        raise ValueError("Line excess lies outside the searched trace aperture")
    return dict(
        trace_pixel=trace,
        emission_peak_pixel=ha["peak_spatial_pixel"],
        offset_from_trace_pixels=offset,
        spatial_snr=ha["snr"],
        selection="Localized line excess within the trace aperture; no minimum spatial separation",
        host_association="unconfirmed",
    )


def add_complex_candidate(spectral, extracted, fwhm):
    """Try only after the blind multi-group search finds no reliable system.

    Ambiguous or spatially rejected multi-group solutions are never overridden.
    Localized emission may coincide with the trace; catalogue z is never consulted.
    """
    if spectral["status"] != "no_reliable_line_system":
        return spectral

    result = dict(spectral)
    attempts = []
    passed = []
    result["method_parameters"] = dict(
        spectral.get("method_parameters", {}),
        alternative_halpha_nii_complex=COMPLEX_RULES.copy(),
    )
    for seed in line_hypotheses(extracted, fwhm):
        attempt = dict(seed=seed)
        try:

            fit = fit_complex(
                extracted["wave_vacuum"],
                extracted["counts"],
                extracted["sigma"],
                seed,
                fwhm,
            )
            group = dict(fit, group="Halpha_NII")
            spatial = spatial_line_check(
                extracted, dict(groups=[group], consistent_groups=["Halpha_NII"]), fwhm
            )
            geometry = localized_complex(
                extracted, dict(spatial=spatial, z_halpha_hypothesis=fit["z"])
            )
            attempt.update(
                fit=fit,
                geometry=geometry,
                status="candidate" if fit["passed"] else "rejected",
            )
            if fit["passed"] and not any(
                abs(a["fit"]["z"] - fit["z"]) < 0.0015 for a in passed
            ):
                passed.append(attempt)
        except ValueError as exc:
            attempt.update(status="rejected", reason=str(exc))
        attempts.append(attempt)
    result["halpha_nii_attempts"] = attempts
    if len(passed) != 1:
        if len(passed) > 1:
            result["status"] = "ambiguous"
        result["halpha_nii_status"] = (
            "ambiguous" if len(passed) > 1 else "no_supported_complex"
        )
        return result
    fit = passed[0]["fit"]
    group = dict(fit, group="Halpha_NII", snr=fit["halpha_snr"])
    solution = dict(
        z=fit["z"],
        z_error=fit["z_stat_error"],
        z_stat_error=fit["z_stat_error"],
        z_error_basis=fit["uncertainty_scope"],
        groups=[group],
        consistent_groups=["Halpha_NII"],
        number_of_groups=1,
    )
    result.update(
        status="candidate",
        z=fit["z"],
        solutions=[solution],
        method="halpha_nii_complex",
        halpha_nii_status="provisional_candidate",
        previous_search_status=spectral["status"],
        spatial_validation=dict(
            passed=True,
            method="localized Halpha complex; separation not required",
            geometry=passed[0]["geometry"],
        ),
        candidate_warning="One blended complex, not three independent line groups; astrophysical identity and systematic errors require review",
    )
    return result


def line_hypotheses(extracted, fwhm):
    """Find Halpha hypotheses from the spectrum alone, without a catalogue prior.

    Masked bands cannot seed a hypothesis.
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
    return [
        float(w[i] / 6564.61 - 1)
        for i in sorted(peaks, key=lambda p: significance[p], reverse=True)[:12]
        if -0.003 <= w[i] / 6564.61 - 1 <= 1
    ]
