"""Conditional line-origin checks. Never assign a transient or host redshift."""

import numpy as np
from . import clear_sky, halpha

# Rest vacuum Å. These are windows for blends, not identifications. Keep the
# 4640 complex out of the He II continuum and He I 5876 out of the C IV fit.
FEATURES = {
    "He II 4686": (4687.0, (4560, 4600), (4750, 4790)),
    "C IV 5801/5812": (5808.0, (5690, 5740), (5840, 5860)),
    "Hβ": (4862.68, (4770, 4810), (4900, 4930)),
}


def apertures(e, width=7):
    """Three disjoint equal-width apertures following the same curved trace."""
    image, var = e["rectified_sky_subtracted"], e["rectified_variance"]
    center = np.rint(e["trace"]).astype(int)
    offsets = np.arange(width) - width // 2
    rows = np.arange(len(center))[:, None]
    flux, noise = [], []
    for shift in (-width, 0, width):
        x = center[:, None] + shift + offsets
        valid = (x >= 0) & (x < image.shape[1])
        ix = (rows, np.clip(x, 0, image.shape[1] - 1))
        v = var[ix]
        good = valid.all(axis=1) & (v > 0).all(axis=1) & e["sky_valid"]
        flux.append(np.where(good, image[ix].sum(axis=1), np.nan))
        noise.append(np.where(good, v.sum(axis=1), np.nan))
    shared = width**2 * e["sky_variance"]
    out = {
        k: (y, np.sqrt(v + shared))
        for k, y, v in zip(("minus", "trace", "plus"), flux, noise)
    }
    # Common sky estimate cancels exactly, including its uncertainty.
    out["contrast"] = (
        flux[1] - (flux[0] + flux[2]) / 2,
        np.sqrt(noise[1] + (noise[0] + noise[2]) / 4),
    )
    return out


def feature(w, y, err, z, lsf, definition):
    center, left, right = definition
    rest = w / (1 + z)
    d = rest - center
    good = clear_sky(w) & np.isfinite(y + err) & (err > 0)
    side = [good & (rest >= lo) & (rest <= hi) for lo, hi in (left, right)]
    radius = max(13, 0.8 * lsf / (1 + z))
    region = abs(d) <= radius
    mask = side[0] | side[1]
    result = dict(
        side_samples=[int(s.sum()) for s in side],
        core_samples=int((good & region).sum()),
        core_total=int(region.sum()),
    )
    if (
        radius >= min(center - left[1], right[0] - center)
        or min(result["side_samples"]) < 4
        or region.sum() < 3
        or not good[region].all()
        or not (d[region].min() < 0 < d[region].max())
    ):
        return dict(result, reason="Incomplete line or sidebands")
    design = np.column_stack((np.ones(len(w)), d))
    a = design[mask] / err[mask, None]
    b = y[mask] / err[mask]
    coef = np.linalg.lstsq(a, b, rcond=None)[0]
    chi = np.sum((b - a @ coef) ** 2) / (len(b) - 2)
    cov = np.linalg.inv(a.T @ a) * max(1, chi)
    weights = design[region].sum(axis=0)
    excess = y[region].sum() - weights @ coef
    sigma = np.sqrt((err[region] ** 2).sum() + weights @ cov @ weights)
    return dict(
        result,
        counts=excess,
        sigma=sigma,
        snr=excess / sigma,
        continuum=coef.tolist(),
        side_chi2red=chi,
    )


def fit(w, data, z, lsf, samples, name, draws):
    y, err = data
    samples["em_" + name] = y
    samples["em_" + name + "_err"] = err
    # Compare both families on identical samples with the same random null.
    # Their maximum accounts for trying both wing families locally.
    tests = {}
    null = []
    for shape, widths in (
        ("gaussian", (25.0, 40.0, 60.0)),
        ("exponential", (30.0, 45.0, 65.0)),
    ):
        result, curves = halpha.compare(
            w,
            y,
            err,
            z,
            lsf,
            profile=shape,
            widths=widths,
            draws=draws,
            exclude_helium=True,
            flexible_core=True,
        )
        tests[shape] = result
        if "combined" not in curves:
            return dict(tests=tests, reason=result["reason"])
        if draws:
            null.append(curves["null_delta"])
        for key in ("combined", "narrow", "used"):
            samples[f"em_{name}_{shape if key=='combined' else key}"] = curves[key]
    best = max(tests, key=lambda k: tests[k]["delta_chi2"])
    model = tests[best]
    out = dict(
        tests=tests,
        best=best,
        delta=model["delta_chi2"],
        nii_delta=model["delta_chi2_nii"],
        counts=model["combined"]["counts_Ha_NII6585_broad"],
    )
    if draws:
        joint = np.maximum(*null)
        samples["em_null"] = joint
        out.update(
            null99=float(np.quantile(joint, 0.99)),
            local_tail=(1 + int((joint >= out["delta"]).sum())) / (draws + 1),
        )
    used = samples["em_" + name + "_used"]
    cores = [abs(w - c * (1 + z)) <= lsf / 2 for c in halpha.REST]
    if any(m.sum() < 2 or not used[m].all() for m in cores):
        out["reason"] = "Incomplete Hα or [N II] core"
    elif min(model["coverage"]) < 0.75:
        out["reason"] = "Incomplete wings"
    elif any(model[k]["grid_edge"] for k in ("combined", "narrow")):
        out["reason"] = "Narrow fit at grid edge"
    elif model["narrow"]["counts_Ha_NII6585_broad"][0] <= 0:
        out["reason"] = "No narrow Hα"
    return out


def measure(e, r, samples, draws=300):
    w, z, lsf = e["wave_vacuum"], r["seed"], r["lsf_A"]
    data = apertures(e)
    fits = {
        k: fit(w, v, z, lsf, samples, k, draws if k == "contrast" else 0)
        for k, v in data.items()
    }
    features = {
        line: {k: feature(w, *v, z, lsf, definition) for k, v in data.items()}
        for line, definition in FEATURES.items()
    }
    result = dict(
        fits=fits,
        features=features,
        windows=FEATURES,
        width_px=7,
        origin="unconfirmed",
        summary="Inconclusive",
        candidate=False,
    )
    test = fits["contrast"]
    if "best" in test:
        checks = {}
        for label, spectrum, degree in (
            ("curved", data["contrast"], 2),
            ("five_pixel", apertures(e, 5)["contrast"], 1),
        ):
            shape = test["best"]
            t, _ = halpha.compare(
                w,
                *spectrum,
                z,
                lsf,
                profile=shape,
                degree=degree,
                widths=(
                    (30.0, 45.0, 65.0) if shape == "exponential" else (25.0, 40.0, 60.0)
                ),
                exclude_helium=True,
                flexible_core=True,
            )
            checks[label] = t
        result["checks"] = checks
    if r["placement"] or r["basis"] not in (
        "Provisional system",
        "Other exposure seed",
    ):
        result["summary"] = "Placement or line identity uncertain"
    elif r["local_arc_samples"] < 3:
        result["summary"] = "No local resolution"
    elif "reason" in test or "reason" in fits["trace"]:
        result["summary"] = test.get("reason") or fits["trace"]["reason"]
    elif test["delta"] <= test["null99"]:
        result.update(summary="No significant central wing excess",nondetection=True)
    else:
        # Alternative continuum and aperture are sensitivity tests, not
        # independent trials. No claim of an electron-scattering mechanism.
        if any(
            t.get("delta_chi2", 0) <= test["null99"]
            or min(t["coverage"]) < 0.75
            or t["combined"]["grid_edge"]
            for t in checks.values()
        ):
            result["summary"] = "Aperture or continuum sensitive"
        elif fits["trace"]["delta"] <= test["null99"]:
            result["summary"] = "Excess only after flank subtraction"
        else:
            result.update(candidate=True, summary="Central Hα wings · review")
    if result["summary"] == "Incomplete wings" and "best" in test:
        if test["delta"] > test["null99"]:
            result["summary"] = "Possible central excess · incomplete wings"
    if result["candidate"] and features["He II 4686"]["contrast"].get("snr", 0) >= 5:
        result["summary"] = "Central Hα wings and He II window excess"
    return result
