"""Conditional H-alpha shape tests in topocentric vacuum counts per pixel.

Profile the continuum and nonnegative line strengths at each trial velocity
and width. Enumerating all active sets also includes exact zero amplitudes.
Repeat the *whole* grid on simulated spectra, conditional on the seed.
"""

from itertools import product
import numpy as np
from scipy.special import ndtr, log_ndtr
from . import clear_sky, pixel_edges, GROUPS

REST = np.array(GROUPS["Halpha_NII"][0])


def gaussian(edges, center, sigma):
    return np.diff(ndtr((edges - center) / sigma))


def exponential(edges, center, scale, sigma):
    """Pixel probabilities for a symmetric exponential convolved with Gaussian LSF."""
    # Average the CDF of Gaussian + Exp(scale) and its reflection.
    u = (edges - center) / sigma
    a = sigma / scale

    def tail(x):
        return np.exp(0.5 * a**2 - a * x + log_ndtr(x - a))

    return np.maximum(0, np.diff(ndtr(u) + 0.5 * (tail(-u) - tail(u))))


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
    profile="gaussian",
    exclude_helium=False,
    flexible_core=False,
    draws=0,
    seed=19093,
    residuals=None,
):
    """Widths are rest Gaussian sigma or exponential e-folding length in Å."""
    if profile not in ("gaussian", "exponential"):
        raise ValueError("Unknown wing shape")
    is_exp = profile == "exponential"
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
    if exclude_helium:
        keep &= abs(w - 6679.99 * (1 + z)) > 1.5 * lsf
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
        wing_profile=profile,
        helium_mask=exclude_helium,
        side_samples=side,
        coverage=coverage,
        intrinsic_fwhm_kms=None,
        accepted_broad=None,
    )
    out["rest_scales_A" if is_exp else "rest_sigmas_A"] = list(widths)
    fwhm_factor = 2 * np.log(2) if is_exp else 2.355
    if min(widths) * (1 + z) * fwhm_factor < 1.6 * lsf:
        return dict(out, reason="Broad grid overlaps narrow model"), dict(used=keep)
    if min(side) < 4 or coverage[0] < 0.7 or keep.sum() < 26:
        return dict(out, reason="Incomplete core or continuum"), dict(used=keep)
    e = error[keep]

    def line(center, sigma):
        return gaussian(edges, center, sigma)[keep]

    def wing(c, width):
        scale = width * (1 + z)
        if is_exp:
            return exponential(edges, c, scale, lsf / 2.355)[keep]
        return line(c, np.hypot(scale, lsf / 2.355))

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
    # For spatial contrasts allow a single intermediate-width blend as the
    # null. A hard upper bound at 1.6 LSF can itself favour two components.
    scales = np.linspace(0.6, 4.0, 35) if flexible_core else np.linspace(0.6, 1.6, 11)
    out["core_scale_range"] = [float(scales[0]), float(scales[-1])]
    for shift, scale in product(offsets, scales):
        c = REST * (1 + z + shift / REST[1])
        narrow = [line(t, lsf * scale * t / c[1] / 2.355) for t in c]
        columns = [narrow[1], narrow[0] / 3 + narrow[2]]
        for width in (0, *widths):
            # The flexible null may itself be broad. In a two-component
            # fit retain a distinct, resolution-scale core and wider wings.
            if flexible_core and width and scale > 1.6:
                continue
            profiles = columns.copy()
            if width:
                profiles.append(wing(c[1], width))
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
                scale in (scales[0], scales[-1])
                or (flexible_core and width and np.isclose(scale, 1.6))
                or shift in (offsets[0], offsets[-1])
            ),
            broad_rest_sigma_A=width if width and not is_exp else None,
            exponential_rest_scale_A=width if width and is_exp else None,
            counts_Ha_NII6585_broad=amps.tolist(),
            chi2=chi2,
            active=list(use),
            conditional_covariance=cov.tolist(),
            coefficients=coef.tolist(),
        )
        for key, val in [(name, model * e), (name + "_residual", data - model)]:
            samples[key] = np.full(len(w), np.nan)
            samples[key][keep] = val
    # Profile out H-alpha, the continuum and kinematics again without [N II].
    # A conditional improvement, not an independent detection of both lines.
    no_nitrogen = [j for j, p in enumerate(params) if not p[3][1]]
    out["delta_chi2_nii"] = float(scores0[best[1]] - scores0[no_nitrogen].max())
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
            template = wing(center, width) / e
            counts = 10 / np.linalg.norm(template)
            injected = delta(null + counts * template[:, None])
            tests.append(
                dict(
                    **{"rest_scale_A" if is_exp else "rest_sigma_A": width},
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
