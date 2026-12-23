# Adapted from EFOSpec bce179d for NOT/ALFOSC.
"""Continuum-subtracted spatial diagnostics on saved, native detector samples.

No sky fitting, flux calibration, source identification or image resampling.
Errors condition on independent input pixels and the selected continuum model.
"""

import numpy as np


def line_profile(
    data,
    wave,
    variance,
    good,
    *,
    center,
    sideband_inner,
    sideband_outer,
    line_halfwidth,
    exclusions,
    min_per_side=4
):
    """Fit a weighted linear continuum separately in each spatial column.

    ``exclusions`` contains observed-wavelength (centre, half-width) pairs for all
    nearby lines, including the target. Widths must be chosen by the caller from
    resolution/line-width and redshift evidence. At least ``min_per_side`` valid
    samples must bracket the connected exclusion envelope containing the target.
    Missing line pixels invalidate that column's integral; they are never zeros.
    Continuum coefficients are shared across the summed line pixels, so their full
    2x2 covariance enters the integral variance. The returned continuum variance
    is at ``center``. Sky, calibration and resampling covariance are not supplied.
    """
    data, wave, variance = [np.asarray(v, float) for v in (data, wave, variance)]
    good = np.asarray(good, bool)
    if data.ndim != 2 or any(v.shape != data.shape for v in (wave, variance, good)):
        raise ValueError("Images must share a two-dimensional shape")
    if not (
        np.isfinite([center, sideband_inner, sideband_outer, line_halfwidth]).all()
        and 0 < line_halfwidth <= sideband_inner < sideband_outer
        and min_per_side >= 2
    ):
        raise ValueError("Invalid windows or minimum continuum support")
    exclusions = np.asarray(exclusions, float)
    if (
        exclusions.ndim != 2
        or exclusions.shape[1] != 2
        or not np.isfinite(exclusions).all()
        or np.any(exclusions[:, 1] <= 0)
    ):
        raise ValueError("Exclusions must be finite centre/positive-halfwidth pairs")
    valid = (
        good
        & np.isfinite(data)
        & np.isfinite(wave)
        & np.isfinite(variance)
        & (variance > 0)
    )
    delta = wave - center
    side = valid & (abs(delta) > sideband_inner) & (abs(delta) < sideband_outer)
    for loc, half in exclusions:
        side &= abs(wave - loc) > half
    # Only overlapping masks extend the target blend. A separate neighbouring
    # line is excluded without discarding the clean continuum between the groups.
    left_edge, right_edge = center - sideband_inner, center + sideband_inner
    for _ in range(len(exclusions)):
        for loc, half in exclusions:
            if loc + half >= left_edge and loc - half <= right_edge:
                left_edge, right_edge = min(left_edge, loc - half), max(
                    right_edge, loc + half
                )
    wanted = np.isfinite(wave) & (abs(delta) < line_halfwidth)
    ncol = data.shape[1]
    residual = np.full(data.shape, np.nan)
    result = {
        k: np.full(ncol, np.nan)
        for k in (
            "profile",
            "profile_variance",
            "continuum",
            "continuum_variance",
            "continuum_chi2",
        )
    }
    flags = np.full(ncol, "INSUFFICIENT_CONTINUUM", dtype="U32")
    support = np.zeros((ncol, 2), int)
    accepted_side = np.zeros_like(good)
    for j in range(ncol):
        m = side[:, j]
        support[j] = [
            np.count_nonzero(m & (wave[:, j] < left_edge)),
            np.count_nonzero(m & (wave[:, j] > right_edge)),
        ]
        if np.any(support[j] < min_per_side):
            continue
        design = np.column_stack([np.ones(data.shape[0]), delta[:, j] / sideband_outer])
        x = design[m]
        y = data[m, j]
        v = variance[m, j]
        normal = x.T @ (x / v[:, None])
        if np.linalg.cond(normal) > 1e10:
            flags[j] = "ILL_CONDITIONED_CONTINUUM"
            continue
        cov = np.linalg.inv(normal)
        beta = cov @ (x.T @ (y / v))
        chi2 = float(np.sum((y - x @ beta) ** 2 / v) / (len(y) - 2))
        # Preserve absolute input variances; separately record model inadequacy.
        result["continuum"][j], result["continuum_variance"][j] = beta[0], cov[0, 0]
        result["continuum_chi2"][j] = chi2
        residual[valid[:, j], j] = (data[:, j] - design @ beta)[valid[:, j]]
        accepted_side[m, j] = True
        line = wanted[:, j]
        if line.sum() < 3 or not np.all(valid[line, j]):
            flags[j] = "INCOMPLETE_LINE_WINDOW"
            continue
        weights = design[line].sum(axis=0)
        result["profile"][j] = residual[line, j].sum()
        result["profile_variance"][j] = (
            variance[line, j].sum() + weights @ cov @ weights
        )
        flags[j] = "OK"
    result.update(
        residual=residual,
        sideband_mask=accepted_side,
        line_mask=wanted & valid,
        valid_pixels=valid,
        flags=flags,
        side_samples=support,
        bracketing_edges=np.array([left_edge, right_edge]),
    )
    return result
