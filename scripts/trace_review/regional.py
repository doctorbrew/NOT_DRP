# Adapted from EFOSpec eb51ee7 for NOT/ALFOSC.
"""Experimental Halpha/[N II] profile comparison on rectified spectral samples.

Inputs are separately reviewed extractions, not an automatic host subtraction.
No classification or deblending claim is made from the fitted width difference.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf
from . import pixel_edges, clear_sky, GROUPS


def fit_profile(wave, flux, sigma, valid, *, redshift, medium, lsf_fwhm):
    wave = np.asarray(wave, float)
    edges = pixel_edges(wave)
    flux, sigma, valid = (
        np.asarray(flux, float),
        np.asarray(sigma, float),
        np.asarray(valid, bool),
    )
    if any(x.shape != wave.shape for x in (flux, sigma, valid)):
        raise ValueError("spectral arrays differ")
    if medium != "vacuum":
        raise ValueError("explicit wavelength medium required")
    if not np.isfinite([redshift, lsf_fwhm]).all() or redshift <= -1 or lsf_fwhm <= 0:
        raise ValueError("invalid redshift or instrumental FWHM")
    rest = np.array([6549.86, 6564.61, 6585.27])
    centre = rest[1] * (1 + redshift)
    use = (
        (abs(wave - centre) < 145)
        & valid
        & clear_sky(wave)
        & np.isfinite(flux)
        & np.isfinite(sigma)
        & (sigma > 0)
    )
    for c in GROUPS["SII"][0]:
        use &= abs(wave - c * (1 + redshift)) > 1.5 * lsf_fwhm
    if (
        min(
            [
                np.sum(use & (abs(wave - c) < lsf_fwhm / 2))
                for c in rest * (1 + redshift)
            ]
        )
        < 3
        or min([np.sum(use & ((wave - centre) * side > 75)) for side in (-1, 1)]) < 5
        or use.sum() < 40
        or wave[0] > centre - 180
        or wave[-1] < centre + 180
    ):
        raise ValueError("insufficient Halpha/[N II] and continuum coverage")
    w = wave[use]
    lo, hi = edges[:-1][use], edges[1:][use]
    scale = np.median(sigma[use])
    y = flux[use] / scale
    e = sigma[use] / scale
    x = (w - centre) / 180

    def evaluate(p):
        # Fit observed width directly, including unresolved lines without a zero-width singularity.
        observed = p[1]
        centres = rest * (1 + redshift) * (1 + p[0] / 299792.458)
        profiles = (
            erf((hi[:, None] - centres) / (np.sqrt(2) * observed))
            - erf((lo[:, None] - centres) / (np.sqrt(2) * observed))
        ) / 2
        return profiles @ [p[3] / 3, p[2], p[3]] + p[4] + p[5] * x

    continuum = np.median(y)
    amp = max(float(np.max(y - continuum)), 1.0) * lsf_fwhm / np.median(np.diff(wave))
    start = [0.0, max(lsf_fwhm / 2, 1.0), amp, amp / 3, continuum, 0.0]
    fit = least_squares(
        lambda p: (evaluate(p) - y) / e,
        start,
        bounds=(
            [-1500, 0.001, 0, 0, -np.inf, -np.inf],
            [1500, 100, np.inf, np.inf, np.inf, np.inf],
        ),
        x_scale="jac",
        max_nfev=2000,
    )
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    if not fit.success or singular[-1] < singular[0] * 1e-8:
        raise ValueError("line-profile fit unconstrained")
    chi = float(fit.fun @ fit.fun / (len(y) - len(start)))
    cov = np.linalg.inv(fit.jac.T @ fit.jac) * max(chi, 1.0)
    observed = fit.x[1]
    width = 2.35482 * observed
    error = 2.35482 * np.sqrt(cov[1, 1])
    factor = 299792.458 / centre
    return dict(
        observed_fwhm_kms=float(width * factor),
        sigma_fwhm_kms=float(error * factor),
        intrinsic_fwhm_kms=None,
        centroid_kms=float(fit.x[0]),
        reduced_chi2=chi,
        at_bound=bool(np.any(fit.active_mask)),
        lsf_fwhm_angstrom=float(lsf_fwhm),
        parameters=fit.x.tolist(),
        model="single Gaussian Halpha and [N II] ratio 3, common regional width",
        uncertainty="Local covariance; fixed Gaussian LSF; no shared extraction covariance",
    ), dict(wave=w, flux=y * scale, sigma=e * scale, model=evaluate(fit.x) * scale)
