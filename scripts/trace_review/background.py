"""Rectified, row-local bounded sky alternatives, separate from PypeIt."""

import numpy as np
from . import clear_sky, pixel_edges


def bounded(e, bands, degree=1, holdout=None):
    """Fit on two flanks. Keep support and covariance for each wavelength row."""
    image = e["rectified_sky_subtracted"] + e["sky"][:, None]
    x = np.arange(image.shape[1])
    (a, b), (c, d) = bands
    if (
        not 0 <= a < b < c < d <= len(x)
        or min(b - a, d - c) < 15
        or degree not in (0, 1, 2)
    ):
        raise ValueError("Invalid sky bands or degree")
    basis = np.vander((x - (a + d) / 2) / (d - a), degree + 1, increasing=True)
    var = e["rectified_variance"]
    support = np.isfinite(image + var) & (var > 0)
    if holdout is not None:
        support &= ~holdout
    left = support & (x >= a) & (x < b)
    right = support & (x >= c) & (x < d)
    ok = (left.sum(1) >= 15) & (right.sum(1) >= 15)
    weight = np.divide(1, var, out=np.zeros_like(var), where=left | right)
    transpose = basis.T[None, :, :] * weight[:, None, :]
    normal = transpose @ basis
    ok &= np.linalg.cond(normal) < 1e8
    cov = np.linalg.inv(np.where(ok[:, None, None], normal, np.eye(degree + 1)))
    model = (basis @ cov @ (transpose @ np.nan_to_num(image)[:, :, None]))[:, :, 0]
    model[~ok] = np.nan
    cov[~ok] = np.nan
    return model, cov, basis, ok


def extract_pair(e, apertures, sky):
    (a, b), (c, d) = apertures
    if not sky[0][1] <= a < b <= c < d <= sky[1][0] or b - a != d - c:
        raise ValueError(
            "Disjoint matched apertures and two flanking sky bands required"
        )
    model, cov, basis, ok = bounded(e, sky)
    sub = e["rectified_sky_subtracted"] + e["sky"][:, None] - model
    specs = []
    sums = []
    for lo, hi in apertures:
        terms = basis[lo:hi].sum(0)
        sums.append(terms)
        f = sub[:, lo:hi].sum(1)
        v = e["rectified_variance"][:, lo:hi].sum(1) + terms @ cov @ terms
        specs.append(
            dict(
                wave=e["wave_vacuum"],
                flux=f,
                sigma=np.sqrt(v),
                valid=ok & np.isfinite(f + v) & (v > 0),
            )
        )
    return specs, sums[0] @ cov @ sums[1], model


def alternatives(e, neighbours):
    """Evaluate every sky trial on exactly the same withheld detector columns."""
    x = np.arange(len(e["spatial_pixel"]))
    mid = int(round(np.median(e["trace"])))
    veto = np.zeros(len(x), bool)
    for trace, radius in neighbours:
        veto |= (x >= min(trace) - radius) & (x <= max(trace) + radius)
    if min(mid, len(x) - mid) < 95:
        raise ValueError("Insufficient bounded sky")
    hold = (abs(x - mid) >= 55) & (abs(x - mid) < 70) & (x % 3 == 0) & ~veto
    if min(np.sum(hold & (s * (x - mid) > 0)) for s in (-1, 1)) < 3:
        raise ValueError("No common two-sided holdout")
    packets = {"holdout": hold}
    summary = []
    for inner in (40, 52):
        bands = [[mid - inner - 40, mid - inner], [mid + inner, mid + inner + 40]]
        if any(np.any(veto[l:h]) for l, h in bands):
            continue
        for degree in (0, 1, 2):
            model, _, _, ok = bounded(e, bands, degree, hold)
            key = f"sky_{inner}_{degree}"
            packets[key] = model
            summary.append(
                dict(name=key, bands=bands, degree=degree, supported_rows=int(ok.sum()))
            )
    if not summary:
        raise ValueError("Sky bands cross neighbouring traces")
    image = e["rectified_sky_subtracted"] + e["sky"][:, None]
    sigma = np.sqrt(e["rectified_variance"])
    common = np.isfinite(image + sigma) & (sigma > 0) & hold
    for s in summary:
        common &= np.isfinite(packets[s["name"]])
    if not common.any():
        raise ValueError("No common supported rows")
    packets["common"] = common
    for s in summary:
        z = (image[common] - packets[s["name"]][common]) / sigma[common]
        s.update(held_out=len(z), median_absolute_pull=float(np.median(abs(z))))
    return summary, packets


def nearby(w, sub, variance, trace, offset, width, z):
    """Equal-width sums from saved sky, using identical wavelength support."""
    edges = pixel_edges(w)
    if (
        not np.isfinite(offset)
        or abs(offset) < width
        or width < 2
        or not np.isfinite(z)
        or not -0.003 <= z <= 1
    ):
        raise ValueError("Invalid offset, aperture width or redshift")
    starts = np.rint(trace[:, None] + [0, offset] - (width - 1) / 2).astype(int)
    if (
        starts.min() < 0
        or starts.max() + width > sub.shape[1]
        or np.any(abs(np.diff(starts, axis=1)) < width)
    ):
        raise ValueError("Apertures overlap or leave detector")
    idx = starts[:, :, None] + np.arange(width)
    rows = np.arange(len(w))[:, None, None]
    f = sub[rows, idx].sum(-1)
    v = variance[rows, idx].sum(-1)
    ok = clear_sky(w) & np.all(np.isfinite(f + v) & (v > 0), axis=1)
    delta = w - 6564.61 * (1 + z)
    line = abs(delta) <= 40
    side = ok & (abs(delta) > 75) & (abs(delta) < 115)
    record = dict(
        offset_px=offset,
        width_px=width,
        z_seed=z,
        common_samples=int(ok.sum()),
        blend="Halpha + [N II]",
        observed_ew_A=None,
    )
    if (
        line.sum() < 10
        or min(np.sum(side & (delta * s > 0)) for s in (-1, 1)) < 5
        or not np.all(ok[line])
        or np.ptp(delta[line]) < 70
    ):
        record["reason"] = "Incomplete blend or continuum"
    else:
        vals = []
        for j in (0, 1):
            X = np.column_stack([np.ones(len(w)), delta / 100])
            weights = X[side].T / v[side, j]
            cov = np.linalg.inv(weights @ X[side])
            cont = X[line] @ (cov @ (weights @ f[side, j]))
            if np.min(cont) <= 0 or (np.min(cont) < 3 * np.sqrt(cov[0, 0])):
                record["reason"] = "Weak continuum"
                break
            step = np.diff(edges)[line]
            ew = np.sum(step * (f[line, j] / cont - 1))
            grad = -(step * f[line, j] / cont**2) @ X[line]
            var = np.sum(v[line, j] * (step / cont) ** 2) + grad @ cov @ grad
            vals.append([float(ew), float(np.sqrt(var))])
        if len(vals) == 2:
            record["observed_ew_A"] = vals
    return record, dict(counts=f, variance=v, valid=ok, starts=starts)
