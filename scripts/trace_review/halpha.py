"""Conditional H-alpha shape tests in topocentric vacuum counts per pixel.

Profile the continuum and nonnegative line strengths at each trial velocity
and width. Enumerating all active sets also includes exact zero amplitudes.
Repeat the *whole* grid on simulated spectra, conditional on the seed.
"""

from itertools import product
import numpy as np
from scipy.special import ndtr
from . import clear_sky, pixel_edges, GROUPS

REST = np.array(GROUPS["Halpha_NII"][0])


def gaussian(edges, center, sigma):
    return np.diff(ndtr((edges - center) / sigma))


def compare(
    w,
    y,
    error,
    z,
    lsf,
    *,
    degree=1,
    window=235.0,
    widths=(25.0, 40.0, 60.0),
    absorption=False,
    draws=0,
    seed=19093,
    residuals=None,
):
    """Gaussian arc proxy convolved in quadrature. Widths are rest sigma in A."""
    w, y, error = map(np.asarray, (w, y, error))
    edges = pixel_edges(w)
    if not (
        0 < lsf < 60
        and -0.003 <= z <= 1
        and degree in (1, 2)
        and len(widths)
        and np.isfinite(widths).all()
        and min(widths) > 0
        and np.isfinite(window)
        and window >= 150
    ):
        raise ValueError("Invalid line test settings")
    center = REST[1] * (1 + z)
    d = w - center
    keep = (abs(d) < window) & np.isfinite(y + error) & (error > 0) & clear_sky(w)
    for c in GROUPS["SII"][0]:
        keep &= abs(w - c * (1 + z)) > 1.5 * lsf
    # [O I] 6365 can enter the outer blue continuum.
    keep &= abs(w - 6365.54 * (1 + z)) > 1.5 * lsf
    side = [int(np.sum(keep & (d * s > 95))) for s in (-1, 1)]
    regions = [abs(d) <= lsf / 2] + [(d * s > 38) & (d * s < 95) for s in (-1, 1)]
    coverage = [float(np.sum(keep & m) / max(1, np.sum(m))) for m in regions]
    windows = {}
    clear = clear_sky(w)
    for name, mask in zip(("core", "blue", "red"), regions):
        windows[name] = dict(
            total=int(mask.sum()),
            used=int((keep & mask).sum()),
            terrestrial=int((~clear & mask).sum()),
            missing=int((clear & mask & ~(np.isfinite(y + error) & (error > 0))).sum()),
            oxygen_b=int((mask & ~clear & (w > 6850) & (w < 6960)).sum()),
        )
    out = dict(
        windows=windows,
        status="inconclusive",
        z_seed=float(z),
        lsf_fwhm_A=lsf,
        degree=degree,
        window_A=window,
        absorption_trial=absorption,
        rest_sigmas_A=list(widths),
        side_samples=side,
        coverage=coverage,
        intrinsic_fwhm_kms=None,
        accepted_broad=None,
    )
    if min(widths) * (1 + z) * 2.355 < 1.6 * lsf:
        return dict(out, reason="Broad grid overlaps narrow model"), dict(used=keep)
    if min(side) < 4 or coverage[0] < 0.7 or keep.sum() < 26:
        return dict(out, reason="Incomplete core or continuum"), dict(used=keep)
    e = error[keep]

    def line(center, sigma):
        return gaussian(edges, center, sigma)[keep]

    X = np.vander(d[keep] / window, degree + 1, increasing=True)
    if absorption:
        # Fixed 3 A rest EW sensitivity, conditional on positive local continuum.
        trough = line(center, np.hypot(12 * (1 + z), lsf / 2.355))
        X[:, 0] -= 3 * (1 + z) * trough / np.median(np.diff(w))
    # Fit the single observed narrow width on a grid spanning possible slit
    # underfill. The broad width grid describes the pre-convolution template.
    matrices = []
    params = []
    offsets = np.linspace(-0.4, 0.4, 9) * lsf
    scales = np.linspace(0.6, 1.6, 11)
    for shift, scale in product(offsets, scales):
        c = REST * (1 + z + shift / REST[1])
        narrow = [line(t, lsf * scale * t / c[1] / 2.355) for t in c]
        columns = [narrow[1], narrow[0] / 3 + narrow[2]]
        for width in (0, *widths):
            profiles = columns.copy()
            if width:
                profiles.append(line(c[1], np.hypot(width * (1 + z), lsf / 2.355)))
            for active in product((False, True), repeat=2):
                use = (*active, True) if width else active
                matrix = np.column_stack([X] + [p for p, t in zip(profiles, use) if t])
                matrices.append(matrix / e[:, None])
                params.append((shift, scale, width, use))
    # Batched projections by active parameter count keep null simulations cheap.
    batches = []
    for n in sorted(set(m.shape[1] for m in matrices)):
        ids = np.array([i for i, m in enumerate(matrices) if m.shape[1] == n])
        mats = np.array([matrices[i] for i in ids])
        batches.append((ids, mats, np.linalg.pinv(mats)))
    narrow_ids = np.array([i for i, p in enumerate(params) if p[2] == 0])

    def scores(data):
        result = np.empty((len(params), data.shape[1]))
        for ids, mats, pinv in batches:
            coeff = pinv @ data
            score = np.sum(coeff * (mats.swapaxes(1, 2) @ data), axis=1)
            score[(coeff[:, X.shape[1] :] < 0).any(axis=1)] = -np.inf
            result[ids] = score
        return result

    data = y[keep] / e
    scores0 = scores(data[:, None])[:, 0]
    best = [narrow_ids[np.argmax(scores0[narrow_ids])], np.argmax(scores0)]
    samples = dict(used=keep)
    for name, i in zip(("narrow", "combined"), best):
        shift, scale, width, use = params[i]
        m = matrices[i]
        coef = np.linalg.lstsq(m, data, rcond=None)[0]
        model = m @ coef
        amps = np.zeros(3)
        amps[np.flatnonzero(use)] = coef[X.shape[1] :]
        chi2 = float(np.sum((data - model) ** 2))
        cov = np.linalg.inv(m.T @ m) * max(1, chi2 / (len(data) - len(coef) - 2))
        out[name] = dict(
            observed_narrow_fwhm_A=float(lsf * scale),
            center_shift_A=float(shift),
            grid_edge=bool(
                scale in (scales[0], scales[-1]) or shift in (offsets[0], offsets[-1])
            ),
            broad_rest_sigma_A=width or None,
            counts_Ha_NII6585_broad=amps.tolist(),
            chi2=chi2,
            active=list(use),
            conditional_covariance=cov.tolist(),
            coefficients=coef.tolist(),
        )
        for key, val in [(name, model * e), (name + "_residual", data - model)]:
            samples[key] = np.full(len(w), np.nan)
            samples[key][keep] = val
    out["delta_chi2"] = float(scores0[best[1]] - scores0[best[0]])
    out["reason"] = (
        "Incomplete wing coverage"
        if min(coverage[1:]) < 0.75
        else "Conditional line identity and LSF"
    )
    if draws:
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=(len(data), draws))
        # Add residual vectors from off-trace apertures when complete. They
        # include sky structure and detector noise, so this is a stress test.
        pool = (
            []
            if residuals is None
            else [v[keep] for v in residuals if np.isfinite(v[keep]).all()]
        )
        if pool:
            noise += np.array(pool)[rng.integers(len(pool), size=draws)].T / e[:, None]
        null = samples["narrow"][keep, None] / e[:, None] + noise

        def delta(sim):
            s = scores(sim)
            return s.max(axis=0) - s[narrow_ids].max(axis=0)

        false = delta(null)
        cutoff = float(np.quantile(false, 0.95))
        tests = []
        for width in widths:
            profile = line(center, np.hypot(width * (1 + z), lsf / 2.355)) / e
            counts = 10 / np.linalg.norm(profile)
            injected = delta(null + counts * profile[:, None])
            tests.append(
                dict(
                    rest_sigma_A=width,
                    injected_counts=float(counts),
                    fraction_above_null95=float(np.mean(injected > cutoff)),
                )
            )
        out["simulations"] = dict(
            draws=draws,
            seed=seed,
            sky_residual_vectors=len(pool),
            null95=cutoff,
            fraction_ge_observed=float(
                (1 + np.sum(false >= out["delta_chi2"])) / (draws + 1)
            ),
            injections=tests,
            scope="Fixed seed and aperture, diagonal noise plus available off-trace residuals. No global detection probability.",
        )
        samples["null_delta"] = false
        # A local review flag only. An unresolved core, a grid edge or a
        # missing wing cannot establish a second component.
        if (
            min(coverage) >= 0.75
            and not any(out[k]["grid_edge"] for k in ("narrow", "combined"))
            and out["narrow"]["counts_Ha_NII6585_broad"][0] > 0
        ):
            out["status"] = (
                "review broad excess"
                if out["delta_chi2"] > cutoff
                else "no significant improvement"
            )
            out["reason"] = "Conditional local comparison"
    return out, samples


def explain(test):
    """Distinguish a withheld fit from a masked wing or a conditional result."""
    if test["status"] != "inconclusive":
        return test["status"].capitalize()
    core = test["windows"]["core"]
    if not core["total"]:
        return "Core outside wavelength coverage"
    if not core["used"] and core["missing"] == core["total"]:
        return "No complete core samples"
    for name, window in test["windows"].items():
        if window["total"] and window["terrestrial"] == window["total"]:
            region = {"blue": "Blue wing", "red": "Red wing", "core": "Core"}[name]
            kind = (
                "O₂ B"
                if window["oxygen_b"] == window["total"]
                else "sky / telluric bands"
            )
            return f"{region} masked by {kind}"
    if test["coverage"][0] < 0.75:
        return "Incomplete core"
    if test["reason"] == "Conditional line identity and LSF":
        if any(test[name]["grid_edge"] for name in ("narrow", "combined")):
            return "Fit at grid boundary"
        if test["narrow"]["counts_Ha_NII6585_broad"][0] <= 0:
            return "No narrow Hα component"
    return test["reason"]


def validate_trials(trials):
    """Audit the local model comparison without claiming a detection."""
    fit = trials["nominal"]
    if "simulations" not in fit:
        return dict(summary=explain(fit))
    sim = fit["simulations"]
    recovery = min(t["fraction_above_null95"] for t in sim["injections"])
    changes = {}
    for key in ("nominal", "small", "wide", "seeing", "saved_sky", "curved"):
        t = trials[key]
        if "combined" not in t or min(t["coverage"]) < .75:
            continue
        baseline = t["narrow"]["counts_Ha_NII6585_broad"][0]
        if baseline > 0:
            changes[key] = 100 * (t["combined"]["counts_Ha_NII6585_broad"][0] / baseline - 1)
    if fit["status"] == "inconclusive":
        summary = explain(fit)
    elif not sim["sky_residual_vectors"]:
        summary = "No complete off-trace controls"
    elif recovery < .9:
        summary = "Weak injection recovery"
    elif not {"nominal", "small", "wide", "saved_sky"} <= changes.keys():
        summary = "Incomplete aperture or sky checks"
    else:
        summary = "Local controls available"
    return dict(summary=summary, recovery_min=recovery, narrow_change_pct=changes,
                off_trace_controls=sim["sky_residual_vectors"])
