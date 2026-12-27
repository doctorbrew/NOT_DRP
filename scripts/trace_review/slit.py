"""Conditional Hα morphology along DET01, independent of source identification.

Core counts use native pixel overlaps and the covariance of the bracketing
continuum. Only the displayed image and spectral slices are rectified.
"""

import numpy as np

from . import GROUPS, clear_sky, pixel_edges

if __package__ == "trace_review":
    from host_lines.spatial import line_profile
else:
    from ..host_lines.spatial import line_profile

WIDTH = 5
CENTERS = np.arange(-3, 4) * WIDTH
HALPHA = GROUPS["Halpha_NII"][0][1]


def _profiles(data, wave, ivar, valid, center, half, grid):
    """Sum a common wavelength interval in each column, requiring complete support."""
    z = center / HALPHA - 1
    exclusions = [
        (c * (1 + z), 2.7 * half)
        for c in (6302.05, 6365.54, 6679.99, *GROUPS["SII"][0])
    ]
    var = np.divide(
        1.0, ivar, out=np.full_like(ivar, np.nan, dtype=float), where=ivar > 0
    )
    fit = line_profile(
        data,
        wave,
        var,
        valid,
        center=center,
        line_halfwidth=half,
        sideband_inner=100.0,
        sideband_outer=240.0,
        exclusions=exclusions,
    )
    n = wave.shape[1]
    packet = dict(
        sideband=fit["sideband_mask"],
        support=fit["side_samples"],
        chi2=fit["continuum_chi2"],
        weights=np.zeros_like(wave),
    )
    for name in ("profile", "error", "continuum", "continuum_error"):
        packet[name] = np.full(n, np.nan)
    image = np.full((len(grid), n), np.nan)
    noise = image.copy()
    for j in range(n):
        w = wave[:, j]
        v = var[:, j]
        if (
            not np.isfinite(w).all()
            or np.any(np.diff(w) <= 0)
            or not np.isfinite(fit["continuum"][j])
        ):
            continue
        X = np.column_stack([np.ones(len(w)), (w - center) / 240.0])
        side = fit["sideband_mask"][:, j]
        cov = np.linalg.inv((X[side].T / v[side]) @ X[side])
        coef = cov @ (X[side].T @ (data[side, j] / v[side]))
        # Do not let a poor local continuum give artificially precise contrasts.
        cov *= max(1.0, fit["continuum_chi2"][j])
        edges = pixel_edges(w)
        overlap = np.maximum(
            0,
            np.minimum(edges[1:], center + half)
            - np.maximum(edges[:-1], center - half),
        )
        weights = overlap / np.diff(edges)
        packet["weights"][:, j] = weights
        line = weights > 0
        if np.isclose(overlap.sum(), 2 * half) and line.sum() >= 3:
            design = weights @ X
            vc = design @ cov @ design
            packet["continuum"][j] = design @ coef
            packet["continuum_error"][j] = np.sqrt(vc)
            if np.all(fit["valid_pixels"][line, j]):
                packet["profile"][j] = weights[line] @ fit["residual"][line, j]
                packet["error"][j] = np.sqrt((weights[line] ** 2) @ v[line] + vc)
        # Interpolate only through adjacent valid native samples. Keep per-bin
        # model variance. Adjacent displayed spectral samples are correlated.
        hi = np.searchsorted(w, grid).clip(1, len(w) - 1)
        lo = hi - 1
        t = (grid - w[lo]) / (w[hi] - w[lo])
        good = fit["valid_pixels"][:, j]
        ok = (
            (t >= 0)
            & (t <= 1)
            & (good[lo] | (t == 1))
            & (good[hi] | (t == 0))
            & clear_sky(grid)
        )

        def interp(values, power=1):
            return np.where(t == 1, 0.0, (1 - t) ** power * values[lo]) + np.where(
                t == 0, 0.0, t**power * values[hi]
            )

        design = np.column_stack([np.ones(len(grid)), (grid - center) / 240.0])
        image[ok, j] = interp(fit["residual"][:, j])[ok]
        noise[ok, j] = (interp(v, 2) + np.sum((design @ cov) * design, axis=1))[ok]
    packet["image"] = image
    packet["spectra"] = np.array(
        [np.mean(image[:, i : i + WIDTH], axis=1) for i in range(0, n, WIDTH)]
    )
    packet["sigma"] = np.array(
        [
            np.sqrt(np.sum(noise[:, i : i + WIDTH], axis=1)) / WIDTH
            for i in range(0, n, WIDTH)
        ]
    )
    return packet


def _moffat(x, fw, beta):
    # Integrate the acquisition proxy over spatial detector pixels.
    alpha = fw / (2 * np.sqrt(2 ** (1 / beta) - 1))
    u = x[:, None] + (np.arange(20) + 0.5) / 20 - 0.5
    p = np.mean((1 + (u / alpha) ** 2) ** (-beta), axis=1)
    return p / p.max()


def _slices(packet, offset):
    out = []
    for i, mu in enumerate(offset):
        part = slice(i * WIDTH, (i + 1) * WIDTH)
        y = packet["profile"][part]
        row = dict(
            offset_px=float(mu),
            core_counts=None,
            core_sigma=None,
            snr=None,
            valid_columns=int(np.isfinite(y).sum()),
        )
        if row["valid_columns"] == WIDTH:
            err = np.linalg.norm(packet["error"][part])
            row.update(
                core_counts=float(y.sum()),
                core_sigma=float(err),
                snr=float(y.sum() / err),
            )
        out.append(row)
    return out


def _extent(packet, x, fw, beta):
    """Compare flank/core ratios on complete columns paired about the central pixel.

    Missing pairs are removed from *every* template. No extrapolation of
    missing light. Keep the ratio test separate from complete slice counts.
    """
    y = packet["profile"]
    v = packet["error"] ** 2
    c = packet["continuum"]
    vc = packet["continuum_error"] ** 2
    good = np.isfinite(y + v + c + vc)
    paired = good & good[::-1]
    d = np.arange(len(x)) - len(x) // 2
    core = paired & (abs(d) <= 2)
    result = dict(
        status="inconclusive",
        reason="Incomplete matched core",
        core_columns=int(core.sum()),
        flanks=[],
    )
    if core.sum() < 3 or not good[len(x) // 2]:
        return result
    yc = y[core].sum()
    vy = v[core].sum()
    cc = c[core].sum()
    vcc = vc[core].sum()
    if yc < 5 * np.sqrt(vy):
        return dict(result, reason="Weak line core")
    models = []
    if fw:
        models = [
            _moffat(x - shift, fw * scale, beta)
            for shift in (-0.5, 0, 0.5)
            for scale in (0.85, 1.0, 1.15)
        ]
    sides_data = []
    for sign in (-1, 1):
        m = paired & (d * sign >= 4) & (d * sign <= 10)
        if m.sum() < 5:
            return dict(result, reason="Incomplete matched flanks")
        yf = y[m].sum()
        vf = v[m].sum()
        sides_data.append((yf, vf, c[m].sum(), vc[m].sum()))
        entry = dict(
            side=sign,
            columns=int(m.sum()),
            line_snr=float(yf / np.sqrt(vf)),
            psf_excess_snr=None,
            continuum_excess_snr=None,
        )
        if models:
            # Compare with the largest projected flank/core ratio in the grid.
            ratio = max(p[m].sum() / p[core].sum() for p in models)
            entry["psf_excess_snr"] = float(
                (yf - ratio * yc) / np.sqrt(vf + ratio**2 * vy)
            )
        if cc > 5 * np.sqrt(vcc):
            cf = c[m].sum()
            vcf = vc[m].sum()
            # D=Y_flank*C_core-Y_core*C_flank. Cov(Y,C)=-Var(C)
            # because both use the same fitted continuum in that aperture.
            variance = (
                cc**2 * vf
                + yc**2 * vcf
                + 2 * cc * yc * vcf
                + cf**2 * vy
                + yf**2 * vcc
                + 2 * cf * yf * vcc
            )
            entry["continuum_excess_snr"] = float(
                (yf * cc - yc * cf) / np.sqrt(variance)
            )
        result["flanks"].append(entry)
    # Symmetric, disjoint columns. Include the negative line-continuum
    # covariance in the contrast of line/continuum ratios.
    (a, va, ca, vca), (b, vb, cb, vcb) = sides_data
    asym = dict(difference=float(b-a), sigma=float(np.sqrt(va+vb)),
                snr=float((b-a)/np.sqrt(va+vb)), relative_snr=None)
    if ca > 5*np.sqrt(vca) and cb > 5*np.sqrt(vcb):
        variance = (ca**2*vb + cb**2*va + b**2*vca + a**2*vcb
                    + 2*ca*a*vcb + 2*cb*b*vca)
        if variance > 0:
            asym["relative_snr"] = float((b*ca-a*cb)/np.sqrt(variance))
    result["asymmetry"] = asym
    if not fw:
        return dict(result, reason="No acquisition PSF proxy")
    sides = [
        s["side"]
        for s in result["flanks"]
        if s["line_snr"] >= 3 and s["psf_excess_snr"] >= 3
    ]
    if sides:
        reason = {
            (-1, 1): "Both flanks exceed seeing proxy",
            (-1,): "Negative flank exceeds seeing proxy",
            (1,): "Positive flank exceeds seeing proxy",
        }[tuple(sides)]
        return dict(result, status="review extension", reason=reason)
    return dict(
        result,
        status="no significant excess",
        reason="No flank exceeds seeing proxy at 3 sigma",
    )


def measure(a, r, samples, beta=None):
    """Assess conditional blended core morphology at fixed detector columns."""
    unavailable = dict(status="unavailable", reason="No usable Hα window", slices=[])
    if r.get("seed") is None:
        return unavailable
    center = HALPHA * (1 + r["seed"])
    half = r["lsf_A"] / 2
    trace = np.asarray(a["trace"])
    w = np.array(
        [np.interp(t, np.arange(len(row)), row) for t, row in zip(trace, a["wave"])]
    )
    rows = abs(w - center) < 260
    core = abs(w - center) <= half
    view = abs(w - center) < 98
    if not (core.sum() >= 3 and view.sum() > 5):
        return unavailable
    anchor = float(np.median(trace[core]))
    mid = int(round(anchor))
    span = len(CENTERS) * WIDTH // 2
    cols = mid + np.arange(-span, span + 1)
    if cols.min() < 0 or cols.max() >= a["data"].shape[1]:
        return unavailable
    x = cols - anchor
    offset = CENTERS + (mid - anchor)
    ix = np.ix_(rows, cols)
    wave = a["wave"][ix].astype(float)
    data = a["data"][ix].astype(float) - a["sky"][ix]
    ivar = a["ivar"][ix].astype(float)
    mask = a["mask"][ix]
    clear = clear_sky(wave)
    packet = _profiles(data, wave, ivar, (mask == 0) & clear, center, half, w[view])
    seeing = r.get("seeing_px")
    fw = (
        float(seeing * (center / 6000.0) ** (-0.2))
        if seeing and np.isfinite(seeing) and seeing > 0 and beta and 1.5 <= beta <= 10
        else None
    )
    samples.update(
        slit_wave=w[view],
        slit_offset=x,
        slit_slice_centers=offset,
        slit_native_rows=np.flatnonzero(rows),
        slit_native_columns=cols,
        slit_native_wave=wave,
        slit_mask=mask,
        slit_psf=_moffat(x, fw, beta) if fw else np.full(len(x), np.nan),
    )
    samples.update({"slit_" + key: v for key, v in packet.items()})
    result = _extent(packet, x, fw, beta)
    result.update(
        center_A=center,
        halfwidth_A=half,
        slice_width_px=WIDTH,
        slices=_slices(packet, offset),
        seeing_px=fw,
        beta=float(beta) if fw else None,
        psf_test="1D Moffat proxy, FWHM ±15%, centering ±0.5 px. Matched offsets 4–10 vs 0–2 px from nearest column.",
        trace_px=anchor,
        trace_drift_px=float(np.ptp(trace[rows])),
        reference="DET01 spatial column minus median trace at Hα. Saved PypeIt sky.",
        scope="Blended core only. Diagonal noise plus local continuum covariance. Shared sky and PSF systematics omitted.",
    )
    if result["trace_drift_px"] > 0.5:
        result.pop("asymmetry", None)
        result.update(
            status="inconclusive", reason="Trace drifts across continuum window"
        )
    if r.get("extract_bit") and np.any(mask == 256):
        trial = _profiles(
            data,
            wave,
            ivar,
            ((mask == 0) | (mask == 256)) & clear,
            center,
            half,
            w[view],
        )
        samples.update({"slit_trial_" + key: v for key, v in trial.items()})
        result["trial"] = dict(
            slices=_slices(trial, offset),
            mask="EXTRACT only reinstated",
            diagnostic_only=True,
        )
    return result
