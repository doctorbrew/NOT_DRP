"""Diagnostic-only component maps, rejected-pixel checks and nebular fits."""

import numpy as np
from scipy.special import betaln
from scipy.optimize import nnls
from . import GROUPS, clear_sky, halpha, pixel_edges, search

if __package__ == "trace_review":
    import host_extract
else:
    from .. import host_extract


def decompose(e, r, samples):
    """Fit rectified full-mask counts on a common wavelength grid, before local sky."""
    w, trace = e["wave_vacuum"], e["trace"]
    fw = r.get("seeing_px") or r["spatial_fwhm_px"]
    widths = fw * (w / 6000) ** -0.2
    if not np.all((widths >= 2) & (widths <= 12)):
        return dict(reason="PSF undersampled or too broad")
    beta = r.get("psf_beta") or 3.4
    if not 1.5 <= beta <= 10:
        return dict(reason="Unsupported Moffat shape")
    cols = np.rint(trace).astype(int)[:, None] + np.arange(-28, 29)
    if cols.min() < 0 or cols.max() >= e["rectified_sky_subtracted"].shape[1]:
        return dict(reason="Incomplete spatial window")
    idx = np.arange(len(w))[:, None], cols
    x = cols - trace[:, None]
    data = e["rectified_sky_subtracted"][idx]
    var = e["rectified_variance"][idx]
    good = np.isfinite(data + var) & (var > 0) & e["sky_valid"][:, None]
    companions = []
    for j, neighbour in enumerate(r.get("neighbours", [])):
        other = samples[f"other{j}"][:, None]
        separation = np.median(abs(other - trace[:, None]))
        if 2 * fw < separation < 23 and 0.7 * fw < neighbour["fwhm"] < 1.4 * fw:
            a = widths[:, None] / (2 * np.sqrt(2 ** (1 / beta) - 1))
            companions.append((1 + ((cols - other) / a) ** 2) ** (-beta))
        else:
            good &= abs(cols - other) > max(neighbour["radius"], neighbour["fwhm"])
    weight = np.divide(1.0, var, out=np.zeros_like(var), where=good)

    # Choose one geometry across the wavelength range, never per emission pixel.
    def fit(shape, rows=slice(None), factor=1.0, shift=0.0):
        width, center, skew = shape
        return host_extract.fit_rows(
            x[rows],
            data[rows],
            weight[rows],
            widths[rows] * factor,
            beta,
            width,
            shift,
            covariance=True,
            host_offset=center,
            asymmetry=skew,
            neighbours=[v[rows] for v in companions],
        )

    sample = slice(None, None, max(1, len(w) // 200))
    shape = (26.0, 0.0, 0.0)
    best = np.inf
    for candidate in [
        shape,
        (32.0, 0.0, 0.0),
        (26.0, -7.0, -0.2),
        (26.0, 7.0, 0.2),
        (32.0, -9.0, 0.2),
        (32.0, 9.0, -0.2),
    ]:
        _, _, score, use, _, _ = fit(candidate, sample)
        if use.sum() >= 0.65 * len(use):
            value = np.median(score[use])
            if value < best * 0.97:
                shape, best = candidate, value
    amp, v, chi, ok, nuisance, cov = fit(shape)
    if not ok.any():
        return dict(reason="Insufficient uncontaminated spatial support")
    alpha = widths[:, None] / (2 * np.sqrt(2 ** (1 / beta) - 1))
    point = (
        amp[:, None]
        * (1 + (x / alpha) ** 2) ** (-beta)
        / (alpha * np.exp(betaln(0.5, beta - 0.5)))
    )
    galaxy = nuisance[:, 0, None] * host_extract.galaxy_profile(x, *shape)
    plane = nuisance[:, 1, None] + nuisance[:, 2, None] * x / shape[0]
    for j, model in enumerate(companions):
        plane += nuisance[:, 3 + j, None] * model
    valid = ok[:, None] & good
    for name, value in dict(
        input=data,
        point=point,
        extended=galaxy,
        background=plane,
        residual=data - point - galaxy - plane,
    ).items():
        samples["component_" + name] = np.where(valid, value, np.nan)
    samples.update(
        component_valid=valid,
        component_cov=np.where(ok[:, None, None], cov, np.nan),
        component_chi2=np.where(ok, chi, np.nan),
        component_width=widths,
    )
    # Within-aperture signed counts. Do not truncate negative fitted backgrounds.
    aperture = abs(x) <= 5
    support = ok & (~aperture | valid).all(axis=1)
    for name, model in [("point", point), ("extended", galaxy)]:
        samples["inner_" + name] = np.where(support, (model * aperture).sum(1), np.nan)
    sensitivity = np.zeros(len(w))
    reliable = (
        support & (chi < 5) & (abs(cov[:, 0, 1]) < 0.95 * np.sqrt(v * cov[:, 1, 1]))
    )
    for factor, shift, geometry in (
        (0.9, 0.0, shape),
        (1.1, 0.0, shape),
        (1.0, -0.35, shape),
        (1.0, 0.35, shape),
        (1.0, 0.0, (shape[0] * 1.2, shape[1], shape[2])),
    ):
        trial, _, _, covered, _, _ = fit(geometry, factor=factor, shift=shift)
        reliable &= covered
        sensitivity = np.maximum(sensitivity, abs(amp - trial))
    error = np.sqrt(v * np.maximum(1.0, chi))
    reliable &= sensitivity <= 0.3 * abs(amp) + 2 * error
    samples.update(
        point_counts=amp,
        point_error=error,
        point_systematic=sensitivity,
        point_supported=reliable,
    )
    windows = {}
    for group in r.get("groups", []):
        band = abs(w - group["center"]) < 2 * r["arc_fwhm_A"]
        if band.any():
            windows[group["group"]] = float(reliable[band].mean())
    return dict(
        supported_rows=int(reliable.sum()),
        windows=windows,
        host_center_px=shape[1],
        asymmetry=shape[2],
        companions=len(companions),
        rows=int(ok.sum()),
        median_chi2=float(np.median(chi[ok])),
        beta=beta,
        host_width_px=shape[0],
        psf="acquisition" if r.get("seeing_px") else "trace proxy",
        median_correlation=float(
            np.median(cov[ok, 0, 1] / np.sqrt(v[ok] * cov[ok, 1, 1]))
        ),
    )


def rejected(a, radius=10):
    """Report contiguous CR runs intersecting the trace. Never clear a bit."""
    dx = np.arange(a["mask"].shape[1]) - a["trace"][:, None]
    cr = ((a["mask"] & 2) != 0) & (abs(dx) <= radius) & np.isfinite(a["wave"])
    from scipy.ndimage import label

    islands, _ = label(cr, structure=np.ones((3, 3)))
    rows = np.flatnonzero(cr.any(axis=1))
    runs = []
    for group in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        if not len(group):
            continue
        w = a["wave"][group][cr[group]]
        runs.append(
            dict(
                lo=float(w.min()),
                hi=float(w.max()),
                islands=int(len(np.unique(islands[group][cr[group]]))),
                pixels=len(w),
                rows=len(group),
                offset_px=float(np.median(dx[group][cr[group]])),
                near_core=bool((abs(dx[group][cr[group]]) <= 3).any()),
            )
        )
    return runs


def peer_line(w, y, err, center, lsf):
    """A complete resolution element in a different exposure, with both sidebands."""
    d = (w - center) / lsf
    core = abs(d) <= 0.5
    valid = clear_sky(w) & np.isfinite(y + err) & (err > 0)
    side = [valid & (sign * d > 2) & (sign * d < 4) for sign in (-1, 1)]
    if (
        core.sum() < 3
        or not valid[core].all()
        or min(m.sum() for m in side) < 4
        or not (d[core].min() < 0 < d[core].max())
    ):
        return None
    mask = side[0] | side[1]
    X = np.column_stack((np.ones(len(w)), d))
    b = y[mask] / err[mask]
    A = X[mask] / err[mask, None]
    coef = np.linalg.lstsq(A, b, rcond=None)[0]
    cov = np.linalg.inv(A.T @ A) * max(1, np.sum((b - A @ coef) ** 2) / (len(b) - 2))
    t = X[core].sum(0)
    return float(
        (y[core].sum() - t @ coef) / np.sqrt((err[core] ** 2).sum() + t @ cov @ t)
    )


def audit_masks(r, peers):
    flags = []
    tested = 0
    coverage = []
    overlaps = []
    z = r.get("seed")
    if z is not None:
        windows = {
            name: (
                min(lines) * (1 + z) - r["arc_fwhm_A"],
                max(lines) * (1 + z) + r["arc_fwhm_A"],
            )
            for name, (lines, _, _) in GROUPS.items()
        }
        center = halpha.REST[1] * (1 + z)
        windows.update(
            {
                "Hα blue wing": (center - 95, center - 38),
                "Hα red wing": (center + 38, center + 95),
                "He II": (4674 * (1 + z), 4700 * (1 + z)),
                "C IV": (5795 * (1 + z), 5821 * (1 + z)),
            }
        )
        for run in r["cr_runs"]:
            names = [
                k
                for k, (lo, hi) in windows.items()
                if lo <= run["hi"] and hi >= run["lo"]
            ]
            if names:
                overlaps.append(dict(**run, windows=names))
    for run in r["cr_runs"]:
        supported = False
        state = dict(
            **run,
            coverage="none",
            fraction=0.0,
            reason="No repeat" if not peers else "No supported samples",
        )
        for other, s in peers:
            factor = r["velocity_factor"] / other["velocity_factor"]
            fw = other["arc_fwhm_A"]
            if run["hi"] - run["lo"] > 6 * fw:
                if not supported:
                    state["reason"] = "Wider than six resolution elements"
                continue
            grid = np.linspace(
                run["lo"],
                run["hi"],
                1 + int(np.ceil((run["hi"] - run["lo"]) / (0.5 * fw))),
            )
            scores = [
                (peer_line(s["w"], s["r6_counts"], s["r6_sigma"], c * factor, fw), c)
                for c in grid
            ]
            scores = [(sn, c) for sn, c in scores if sn is not None]
            if not scores:
                continue
            supported = True
            fraction = len(scores) / len(grid)
            if fraction > state["fraction"]:
                state.update(
                    fraction=fraction,
                    peer=other["raw"],
                    reason="",
                    coverage="full" if fraction == 1 else "partial",
                )
            sn, c = max(scores)
            if "peer_data" in s:
                k = int(np.clip(round(run.get("offset_px", 0)), -10, 10)) + 10
                for span, label in [(fw, "matched_snr"), (2 * fw, "wide_snr")]:
                    score = peer_line(
                        s["w"],
                        s["peer_data"][:, k],
                        s["peer_err"][:, k],
                        c * factor,
                        span,
                    )
                    if score is not None and score > state.get(label, -np.inf):
                        state[label] = score
            if sn >= 5:
                flags.append(dict(**run, peer=other["raw"], wave=float(c), peer_snr=sn))
        tested += int(supported)
        coverage.append(state)
    return dict(
        runs=len(r["cr_runs"]),
        tested=tested,
        intervals=coverage,
        full=sum(i["coverage"] == "full" for i in coverage),
        partial=sum(i["coverage"] == "partial" for i in coverage),
        missing=len(coverage) - tested,
        flags=flags,
        overlaps=overlaps,
    )


def joint_redshift(items):
    """Profile independent line amplitudes and continua at a shared corrected z."""
    items = [
        (r, s)
        for r, s in items
        if r.get("placement") == ""
        and r["basis"] in ("Provisional system", "Other exposure seed")
        and r["seed"] is not None
    ]
    seeds = [(1 + r["seed"]) * r["velocity_factor"] - 1 for r, _ in items]
    if not seeds:
        return dict(reason="No verified placement and line seed")
    if (
        len(set(r["raw"] for r, _ in items)) != len(items)
        or len(set(r["target"] for r, _ in items)) != 1
        or len(set(r["velocity_type"] for r, _ in items)) != 1
        or np.ptp(seeds) > 0.0015
    ):
        return dict(reason="Duplicate or inconsistent exposures")
    z0 = float(np.median(seeds))
    grid = z0 + np.linspace(-0.0015, 0.0015, 121)
    candidates = {}
    for r, s in items:
        w, y, e = s["w"], s["r10_counts"], s["r10_sigma"]
        f = r["velocity_factor"]
        fw = r["arc_fwhm_A"]
        valid = clear_sky(w) & np.isfinite(y + e) & (e > 0)
        for group in ("OII", "Hbeta", "OIII", "SII", "Halpha_NII"):
            if (
                group == "Halpha_NII"
                and r.get("emission", {})
                .get("fits", {})
                .get("contrast", {})
                .get("delta", 0)
                > 9
            ):
                continue
            rest = np.array(GROUPS[group][0])
            c = rest * (1 + z0) / f
            if (
                min(
                    np.sum(valid & ((w < c.min() - fw) & (w > c.min() - 3 * fw))),
                    np.sum(valid & ((w > c.max() + fw) & (w < c.max() + 3 * fw))),
                )
                < 4
            ):
                continue
            if any(np.sum((abs(w - v) < fw / 2) & valid) < 3 for v in c):
                continue
            local = valid & (w > c.min() - 3 * fw) & (w < c.max() + 3 * fw)
            a = search.fit_group(
                w, np.where(valid, y, np.nan), e, (1 + z0) / f - 1, group, fw
            )
            if (
                not a
                or a["width_bound"]
                or a["core_coverage"] < 0.75
                or a["snr"] < 3
                or a["delta_chi2"] < 9
                or not 0 < a["z_stat_error"] * rest.mean() < fw / 3
                or abs((1 + a["z"]) * f - 1 - z0) > 0.001
            ):
                continue
            # Remove nuisance continuum before nonnegative line regression.
            u = w[local]
            err = e[local]
            q, _ = np.linalg.qr(
                np.column_stack((np.ones(len(u)), u - u.mean())) / err[:, None]
            )

            def project(x):
                return x - q @ (q.T @ x)

            data = project(y[local] / err)
            values = []
            for z in grid:
                m = np.exp(
                    -0.5
                    * ((u[:, None] - rest * (1 + z) / f) / (a["fwhm_angstrom"] / 2.355))
                    ** 2
                )
                if group == "OIII":
                    m = m[:, 1:] + m[:, :1] / 2.98
                if group == "Halpha_NII":
                    m = np.c_[m[:, 1], m[:, 2] + m[:, 0] / 3]
                values.append(nnls(project(m / err[:, None]), data)[1] ** 2)
            v = np.array(values)
            gain = (data @ data - v) / max(1, a["chi2_reduced"])
            if gain.max() < 9 or v.argmin() in (0, len(grid) - 1):
                continue
            part = dict(
                raw=r["raw"],
                group=group,
                z=float(grid[v.argmin()]),
                snr=a["snr"],
                floor=a["blend_centroid_floor"],
            )
            candidates.setdefault(group, []).append(
                (part, gain, a["detected"] and gain.max() >= 25)
            )

    parts, scores = [], []
    for group, fits in candidates.items():
        # A marginal line may contribute only with independent repeat support
        # at a common velocity. A blend is one group, even across many frames.
        profile = np.sum([gain for _, gain, _ in fits], axis=0)
        peak = profile.argmax()
        repeat = (
            len(fits) >= 2
            and profile[peak] >= 30
            and sum(p["snr"] ** 2 for p, _, _ in fits) >= 25
            and all(gain[peak] >= 9 for _, gain, _ in fits)
        )
        for part, gain, strong in fits:
            if strong or repeat:
                parts.append(dict(part, support="single" if strong else "repeat"))
                scores.append(gain.max() - gain)
    names = {p["group"] for p in parts}
    if len(names) < 2 or not names.intersection({"OII", "OIII", "SII"}):
        return dict(
            reason="Need two groups including a forbidden-line group", parts=parts
        )
    if np.ptp([p["z"] for p in parts]) > 0.0015:
        return dict(reason="Inconsistent nebular velocities", parts=parts)
    total = np.sum(scores, axis=0)
    best = total.argmin()
    band = grid[total <= total.min() + 1]
    if band[0] == grid[0] or band[-1] == grid[-1]:
        return dict(reason="Unbounded fit", parts=parts)
    return dict(
        z=float(grid[best]),
        frame=items[0][0]["velocity_type"],
        parts=parts,
        exposures=len(set(p["raw"] for p in parts)),
        groups=sorted(names),
        conditional_half_range=float(
            max(
                max(abs(band - grid[best])),
                grid[1] - grid[0],
                max(p["floor"] for p in parts),
            )
        ),
    )


def limits(r, s, draws=2000):
    """Invert one-sided fixed-template recovery tests in aperture-contrast counts.

    At fixed core kinematics continuum, narrow Ha and NII are linear nuisance
    terms. Residualise each wing against them, then project injected spectra.
    """
    em = r.get("emission", {})
    t = em.get("fits", {}).get("contrast", {})
    if (
        not em.get(
            "nondetection", em.get("summary") == "No significant central wing excess"
        )
        or "best" not in t
    ):
        return dict(reason="Requires a covered, placed nondetection")
    narrow = t["tests"]["gaussian"]["narrow"]
    z = r["seed"]
    fw = r["lsf_A"]
    w = s["w"]
    use = s["em_contrast_used"]
    edges = pixel_edges(w)
    centers = halpha.REST * (1 + z + narrow["center_shift_A"] / halpha.REST[1])
    y = s["em_contrast"][use]
    err = s["em_contrast_err"][use]
    core = [
        halpha.gaussian(
            edges, c, narrow["observed_narrow_fwhm_A"] * c / centers[1] / 2.355
        )[use]
        for c in centers
    ]
    x = (w[use] - centers[1]) / 235
    X = (
        np.column_stack([np.ones(len(y)), x, core[1], core[0] / 3 + core[2]])
        / err[:, None]
    )
    if np.linalg.cond(X) > 1e5:
        return dict(reason="Degenerate core fit")
    q, _ = np.linalg.qr(X)
    null = q @ (q.T @ (y / err))
    scale = max(1.0, np.sqrt(np.sum((y / err - null) ** 2) / (len(y) - 4)))
    rng = np.random.default_rng(8145)
    noise = rng.normal(size=(len(y), draws)) * scale
    tests = []
    for sigma in (25.0, 40.0, 60.0):
        g = (
            halpha.gaussian(edges, centers[1], np.hypot(sigma * (1 + z), fw / 2.355))[
                use
            ]
            / err
        )
        v = g - q @ (q.T @ g)
        if np.linalg.norm(v) < 0.15 * np.linalg.norm(g):
            continue
        weights = v / (v @ v)
        observed = float(weights @ (y / err))
        recovered = weights @ (null[:, None] + noise)
        # 95% of injections at the bound exceed the measured signed amplitude.
        # Flooring negative observations at zero widens the bound.
        bound = max(0.0, observed) - float(np.quantile(recovered, 0.05))
        # Independent holdout, never reuse the draws that set the bound.
        check = weights @ (
            null[:, None] + rng.normal(size=noise.shape) * scale + bound * g[:, None]
        )
        if bound > 0 and observed < np.quantile(recovered, 0.99):
            tests.append(
                dict(
                    rest_sigma_A=sigma,
                    upper_counts=bound,
                    fraction=float(np.mean(check > observed)),
                    estimate=observed,
                )
            )
    return dict(
        draws=draws,
        seed=8145,
        noise_scale=float(scale),
        tests=tests,
        reason="Conditional 95% upper limits" if tests else "No supported nondetection",
    )


def measure(a, e, r, s, host):
    # Matched local strips for comparing masks on dithered traces.
    x = (
        np.rint(e["trace"]).astype(int)[:, None, None]
        + np.arange(-10, 11)[None, :, None]
        + np.arange(-2, 3)
    )
    data = e["rectified_sky_subtracted"]
    if x.min() >= 0 and x.max() < data.shape[1]:
        idx = np.arange(len(data))[:, None, None], x
        s["peer_data"] = data[idx].sum(2)
        s["peer_err"] = np.sqrt(e["rectified_variance"][idx].sum(2))
    r["cr_runs"] = rejected(a)
    r["psf_beta"] = host.get("point", {}).get("beta")
    proxy = r.get("inputs", {}).get("wide_seeing")
    if proxy and not r.get("seeing_px") and not r["placement"]:
        r["components"] = decompose(
            e, dict(r, seeing_px=proxy["fwhm_px"], psf_beta=proxy["beta"]), s
        )
        if "rows" in r["components"]:
            r["components"]["psf"] = "wide acquisition proxy"
    else:
        r["components"] = decompose(e, r, s)
    r["limits"] = limits(r, s)


def visit(items):
    """Use one matched visit only. The caller verifies exposure membership."""
    try:
        joint = joint_redshift(items)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        joint = dict(reason=f"Nebular fit unavailable ({exc})")
    return {
        r["raw"]: dict(
            nebular=joint,
            cr_audit=audit_masks(
                r, [(peer, s) for peer, s in items if peer["raw"] != r["raw"]]
            ),
        )
        for r, _ in items
    }
