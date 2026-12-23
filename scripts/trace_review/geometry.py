# Adapted from EFOSpec eb51ee7 for NOT/ALFOSC.
"""Independent local contrast checks and measured point-source apertures.

All distances are binned spatial detector pixels. A collapsed-profile peak
alone does not establish a trace or an astrophysical identification.
"""

import numpy as np


def _turnover_significance(data, ivar, distance, good, fwhm, inflation):
    """Compare the core with each shoulder on the same detector rows.

    No fitted spatial slope is removed: doing so can manufacture a peak on a
    curved monotonic wing. Row-wise differences cancel the spectral sky level.
    """
    regions = [
        abs(distance) <= 0.25 * fwhm,
        (distance >= -1.25 * fwhm) & (distance <= -0.6 * fwhm),
        (distance >= 0.6 * fwhm) & (distance <= 1.25 * fwhm),
    ]
    means, variances, valid = [], [], []
    for region in regions:
        weight = np.where(good & region, ivar, 0.0)
        total = weight.sum(axis=1)
        means.append(
            np.divide(
                (np.where(weight > 0, data, 0.0) * weight).sum(axis=1),
                total,
                out=np.zeros(len(data)),
                where=total > 0,
            )
        )
        variances.append(
            np.divide(1.0, total, out=np.zeros(len(data)), where=total > 0)
        )
        valid.append(total > 0)
    rows = np.logical_and.reduce(valid)
    if np.count_nonzero(rows) < max(3, (len(data) + 1) // 2):
        return [None, None]
    result = []
    for side in (1, 2):
        weight = 1 / (variances[0][rows] + variances[side][rows])
        difference = means[0][rows] - means[side][rows]
        result.append(
            float(np.sum(weight * difference) / np.sqrt(weight.sum()) / inflation)
        )
    return result


def trace_evidence(data, ivar, trace, fwhm, *, support=None, bins=6):
    """Test a Gaussian core against a local linear background in spectral bins.

    Use propagated noise and inflate by excess spatial residual scatter. Require
    positive local contrast and a two-sided turnover in at least half the bins; emission-line-only objects
    are deliberately sent to review, not declared absent. No trace is reshaped.
    """
    data, ivar, trace = map(lambda a: np.asarray(a, float), (data, ivar, trace))
    if data.ndim != 2 or data.shape != ivar.shape or trace.shape != (len(data),):
        raise ValueError("trace evidence geometry mismatch")
    if not np.isfinite(fwhm) or fwhm <= 0 or not np.isfinite(trace).all():
        raise ValueError("finite trace and positive FWHM required")
    good = np.isfinite(data) & np.isfinite(ivar) & (ivar > 0)
    if support is not None:
        good &= np.asarray(support, bool)
    distance = np.arange(data.shape[1])[None, :] - trace[:, None]
    records = []
    for rows in np.array_split(np.arange(len(data)), bins):
        use = good[rows] & (abs(distance[rows]) <= max(8.0, 2.5 * fwhm))
        d = distance[rows][use]
        values = data[rows][use]
        weight = ivar[rows][use]
        # Both flanks must be measured; a peak on a sky-support edge is not enough.
        supported = all(
            np.count_nonzero(d * side > 1.5 * fwhm) >= len(rows) * 2 for side in (-1, 1)
        )
        if not supported or len(d) < 10:
            records.append(dict(snr=None, supported=False))
            continue
        core = np.exp(-0.5 * (d / (fwhm / 2.354820045)) ** 2)
        # Remove each row's median to avoid wavelength-dependent sky variance
        # dominating the local spatial test; the fitted intercept absorbs offsets.
        row_median = np.zeros(len(rows))
        valid_rows = use.any(axis=1)
        row_median[valid_rows] = np.nanmedian(
            np.where(use[valid_rows], data[rows][valid_rows], np.nan), axis=1
        )
        values = (data[rows] - row_median[:, None])[use]
        design = np.column_stack([core, np.ones(len(d)), d])
        a = design * np.sqrt(weight[:, None])
        b = values * np.sqrt(weight)
        coeff, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        if rank != 3:
            records.append(dict(snr=None, supported=False))
            continue
        residual = (values - design @ coeff) * np.sqrt(weight)
        inflation = max(1.0, 1.4826 * np.median(abs(residual - np.median(residual))))
        error = np.sqrt(np.linalg.inv(a.T @ a)[0, 0]) * inflation
        shoulders = _turnover_significance(
            data[rows], ivar[rows], distance[rows], use, fwhm, inflation
        )
        records.append(
            dict(
                snr=float(coeff[0] / error),
                supported=True,
                shoulder_snr=shoulders,
                turnover=all(s is not None and s >= 3 for s in shoulders),
            )
        )
    passing = sum(
        r["snr"] is not None and r["snr"] >= 3 and r.get("turnover", False)
        for r in records
    )
    return dict(
        accepted=passing >= (bins + 1) // 2,
        positive_bins=passing,
        bins=records,
        minimum_bin_snr=3.0,
        required_positive_bins=(bins + 1) // 2,
        minimum_shoulder_snr=3.0,
        method="local Gaussian contrast plus core above both shoulders in independent spectral bins",
        identity_confirmed=False,
    )


def measured_aperture(data, ivar, trace, fwhm, *, neighbours=()):
    """Grow a trace-aligned aperture until both wings reach the profile noise.

    At least 99.7% of a Gaussian core (3 sigma), then three consecutive
    noise-consistent wing pixels on each side. A neighbour/detector boundary
    before that point is an explicit failure, never a claim of total flux.
    """
    ny, nx = data.shape
    data = np.where(np.isfinite(ivar) & (ivar > 0), data, np.nan)
    reach = min(50, int(np.floor(np.min(trace))), int(np.floor(nx - 1 - np.max(trace))))
    if reach < 5:
        raise ValueError("no uncontaminated room to measure both aperture wings")
    offsets = np.arange(-reach, reach + 1)
    x = np.arange(nx)
    aligned = np.array(
        [
            np.interp(t + offsets, x, row, left=np.nan, right=np.nan)
            for t, row in zip(trace, data)
        ]
    )
    noise_rows = np.where(ivar > 0, 1 / np.sqrt(np.maximum(ivar, 1e-30)), np.nan)
    noise_aligned = np.array(
        [
            np.interp(t + offsets, x, row, left=np.nan, right=np.nan)
            for t, row in zip(trace, noise_rows)
        ]
    )
    profile = np.nanmedian(aligned, axis=0)
    noise = (
        1.2533
        * np.nanmedian(noise_aligned, axis=0)
        / np.sqrt(np.maximum(np.sum(np.isfinite(aligned), axis=0), 1))
    )
    minimum = max(2, int(np.ceil(3 * fwhm / 2.354820045)))
    cap = min(
        float(np.min(trace) - 3), float(nx - 4 - np.max(trace)), float(offsets[-1] - 2)
    )
    for other, fw, radius in neighbours:
        cap = min(
            cap,
            float(np.min(abs(np.asarray(other) - trace)))
            - max(1.5 * fw, radius + 0.5)
            - 1,
        )
    flank = (abs(offsets) >= max(minimum + 3, int(0.7 * cap))) & (abs(offsets) <= cap)
    if flank.sum() < 6 or cap < minimum + 3:
        raise ValueError("no uncontaminated room to measure both aperture wings")
    flank &= np.isfinite(profile)
    if min(np.sum(flank & (side * offsets > 0)) for side in (-1, 1)) < 3:
        raise ValueError("Missing flank support")
    baseline = np.polyval(np.polyfit(offsets[flank], profile[flank], 1), offsets)
    residual = profile - baseline
    scatter = 1.4826 * np.nanmedian(
        abs(residual[flank] - np.nanmedian(residual[flank]))
    )
    threshold = 2 * np.maximum(noise, scatter)
    radii = []
    for side in (-1, 1):
        for radius in range(minimum, int(cap) - 1):
            cells = np.isin(offsets, side * np.arange(radius, radius + 3))
            if np.all(abs(residual[cells]) <= threshold[cells]):
                radii.append(radius)
                break
        else:
            raise ValueError(
                "source wings do not reach background before a neighbour or detector boundary"
            )
    radius = float(max(radii) + 0.5)
    return radius, dict(
        radius_pixels=radius,
        missing_samples_per_offset=np.sum(~np.isfinite(aligned), axis=0).tolist(),
        offsets_px=offsets.tolist(),
        fwhm_pixels=float(fwhm),
        gaussian_core_fraction=0.9973,
        wing_threshold_sigma=2.0,
        wing_run_pixels=3,
        method="trace-aligned median growth to noise-consistent wings",
        total_flux_guaranteed=False,
        neighbour_limited_radius_pixels=float(cap),
    )


def arc_checks(path, image, grid, first):
    """Local empirical arc width and end-point prediction from held-out IDs."""
    from astropy.io import fits
    from . import calibration

    calibration.read_arc(path, image)
    with fits.open(path) as hd:
        fit = hd[3].data[0]
        if hd[3].header["FUNC"] != "legendre" or hd[4].header["FUNC"] != "polynomial2d":
            raise ValueError("Unsupported arc model")
        ok = fit["gpm"].astype(bool)
        x, y = fit["xval"][ok], fit["yval"][ok]
        order = int(fit["order"])
        if len(x) < order + 4:
            raise ValueError("Insufficient lamp lines for holdout")
        idx = np.argsort(x)
        hold = []
        for j in (idx[0], idx[-1]):
            use = idx[idx != j]
            model = np.polynomial.Legendre.fit(
                x[use], y[use], order, w=fit["weights"][ok][use]
            )
            hold.append(float(model(x[j]) - y[j]))
        widths = hd[4].data[0]
        use = widths["gpm"].astype(bool) & (abs(widths["x2"] - 0.5) < 0.2)
        pixels = widths["xval"][use]
        values = widths["yval"][use]
        wave = np.interp(
            pixels - first, np.arange(len(grid)), grid, left=np.nan, right=np.nan
        )
        lsf = values * np.interp(
            pixels - first, np.arange(len(grid)), np.gradient(grid)
        )
        good = np.isfinite(wave + lsf) & (values > 2) & (values < 12)
        return (
            dict(holdout_predicted_minus_id_A=hold, lines=len(x)),
            wave[good],
            lsf[good],
        )


def correlations(wave, left, right):
    """Internal blue/red slit-side consistency. No absolute correction."""
    from scipy.ndimage import median_filter

    result = []
    for ix in np.array_split(np.arange(len(wave)), 6):
        x, y = left[ix], right[ix]
        ok = np.isfinite(x + y)
        item = dict(
            bounds_A=wave[ix[[0, -1]]].tolist(), valid=int(ok.sum()), lag_px=None
        )
        if ok.sum() >= 0.8 * len(ix):

            def high(a):
                s = np.interp(wave[ix], wave[ix][ok], a[ok])
                return s - median_filter(s, 21)

            a, b = high(x), high(y)
            scores = []
            for lag in range(-4, 5):
                keep = (ok & np.roll(ok, lag))[4:-4]
                u, v = a[4:-4][keep], np.roll(b, lag)[4:-4][keep]
                scores.append(
                    float(np.corrcoef(u, v)[0, 1]) if min(u.std(), v.std()) > 0 else 0.0
                )
            peak = int(np.argmax(scores))
            item.update(scores=scores, peak=scores[peak])
            if 0 < peak < 8 and scores[peak] > 0.5:
                item["lag_px"] = peak - 4
        result.append(item)
    return result
