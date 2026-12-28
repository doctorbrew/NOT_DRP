"""ALFOSC horizontal-slit geometry and independent Gaia DR3 registration."""

import re

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit, least_squares


def frame(path):
    """ALFOSC stores full-detector reference pixels even in subwindows."""
    with fits.open(path) as hdus:
        h = hdus[0].header
        data = hdus[1].data.astype(float)
        data[data > 1e6] = np.median(data)
        w = WCS(hdus[1].header).celestial
        x0, x1, y0, y1 = map(int, re.findall(r"\d+", h["DETWIN1"]))
        bins = np.array([h["DETXBIN"], h["DETYBIN"]], int)
        if not np.array_equal(data.shape[::-1] * bins, [x1 - x0 + 1, y1 - y0 + 1]):
            raise ValueError("Inconsistent detector window or binning")
        w.wcs.crpix -= np.array([x0 - 1, y0 - 1]) / bins
        if not w.wcs.has_cd() or not np.isclose(
            abs(np.linalg.det(w.wcs.cd)) ** 0.5 * 3600, 0.214 * bins[0], rtol=0.05
        ):
            raise ValueError("Check ALFOSC image WCS and scale")
        return data, w, h


def peaks(d, *, deep=False):
    v = gaussian_filter(d, 1.8) - gaussian_filter(d, 12)
    sig = 1.4826 * np.median(abs(v))
    y, x = np.where((maximum_filter(v, 9 if deep else 13) == v)
                    & (v > (3.5 if deep else 5) * sig))
    mx, my = (14, 14) if deep else (45, 40)
    good = (x > mx) & (x < d.shape[1] - mx) & (y > my) & (y < d.shape[0] - my)
    order = np.argsort(-v[y[good], x[good]])
    return np.c_[x[good], y[good]][order]


def centroid(d, x, y):
    z = d[y - 10 : y + 11, x - 10 : x + 11]
    yy, xx = np.mgrid[-10:11, -10:11]

    def gaussian(p, b, a, u, v, s, t):
        return (
            b + a * np.exp(-0.5 * ((xx - u) ** 2 / s**2 + (yy - v) ** 2 / t**2))
        ).ravel()

    fit, _ = curve_fit(
        gaussian,
        0,
        z.ravel(),
        p0=(np.median(z), z.max() - np.median(z), 0, 0, 3, 3),
        bounds=([-np.inf, 0, -4, -4, 0.5, 0.5], [np.inf, np.inf, 4, 4, 10, 10]),
    )
    return fit[2:4] + [x, y]


def gaia_pixels(w, h, gaia):
    """Propagate Gaia DR3 to the exposure date and project to zero-based pixels."""
    dt = Time(h["DATE-OBS"]).jyear - 2016.0
    ra = gaia["ra"] + np.ma.filled(gaia["pmra"], 0) * dt / 3.6e6 / np.cos(
        np.deg2rad(gaia["dec"])
    )
    dec = gaia["dec"] + np.ma.filled(gaia["pmdec"], 0) * dt / 3.6e6
    return w.all_world2pix(np.c_[ra, dec], 0)


def _offset(stars, xy, limit, nstar):
    offsets = (stars[:nstar, None, :] - xy[None, :, :]).reshape(-1, 2)
    hist, b, _ = np.histogram2d(*offsets.T, bins=2*limit, range=[[-limit, limit]] * 2)
    hist = gaussian_filter(hist, 1.5)
    return b[np.asarray(np.unravel_index(hist.argmax(), hist.shape))] + 0.5


def transfer(d, w, h, gaia, origin, wide, registered, wide_rms):
    """Review-only translation from an independently Gaia-registered wide image."""
    ref = w.all_world2pix([origin], 0)[0]
    direct = gaia_pixels(w, h, gaia)
    stars = peaks(d, deep=True)
    field = peaks(wide, deep=True)
    if min(len(stars), len(field), len(direct)) < 6:
        raise ValueError("Too few field stars for transfer")
    guess = _offset(stars, direct, 220, 180)

    def project(p):
        return w.all_world2pix(registered.all_pix2world(p, 0), 0)

    def offsets(xy, source=None):
        dist, j = cKDTree(stars).query(xy + guess)
        # Reciprocal nearest neighbours only, outside the host.
        _, k = cKDTree(xy + guess).query(stars)
        use = (dist < 4) & (k[j] == np.arange(len(j))) & (np.linalg.norm(xy-ref, axis=1) > 15)
        if not use.any():
            raise ValueError("No common field stars")
        obs = np.array([centroid(d, *p) for p in stars[j[use]]])
        predicted = xy[use] if source is None else project(
            [centroid(wide, *p) for p in source[use]]
        )
        delta = obs - predicted
        good = np.linalg.norm(delta - np.median(delta, axis=0), axis=1) < 1.5
        return delta[good]

    ties = offsets(project(field), field)
    check = offsets(direct)
    if len(ties) < 6 or len(check) < 3:
        raise ValueError("Insufficient independent Gaia or wide matches")
    shift = np.median(ties, axis=0)
    scale = 3600 * np.sqrt(abs(np.linalg.det(w.wcs.cd)))
    rms = np.hypot(wide_rms, scale * np.sqrt(np.mean(np.sum((ties-shift)**2, axis=1))))
    agreement = scale * np.linalg.norm(np.median(check, axis=0) - shift)
    if not (rms <= .2 and agreement <= .2):
        raise ValueError("Wide and direct registrations disagree or exceed 0.2 arcsec")
    fit = w.deepcopy()
    fit.wcs.crpix += shift
    fit.wcs.set()
    return fit, scale, len(ties), rms, len(check), agreement


def solve(d, w, h, gaia, origin, *, deep=False):
    """Fit pixel coordinates as an affine function of the nominal TAN projection."""
    xy = gaia_pixels(w, h, gaia)
    ref = w.all_world2pix([origin], 0)[0]
    s = peaks(d, deep=deep)
    if len(s) < 6 or len(xy) < 6:
        raise ValueError("Too few field stars for registration")
    # A previous pointing can leave the WCS more than 100 pixels off.
    limit, nstar = (220, 180) if deep else (100, 80)
    guess = _offset(s, xy, limit, nstar)
    dist, j = cKDTree(s).query(xy + guess)
    # Exclude the target and nearby host from the registration.
    match = (dist < (4 if deep else 6)) & (np.linalg.norm(xy - ref, axis=1) > 15)
    chosen = np.flatnonzero(match)
    ranked = chosen[np.argsort(dist[chosen])]
    keep = np.unique(j[ranked], return_index=True)[1]
    match[:] = False
    match[ranked[keep]] = True
    obs = np.array([centroid(d, *v) for v in s[j[match]]])
    a = np.c_[xy[match] - ref, np.ones(match.sum())]
    use = np.ones(len(a), bool)
    for limit in [5, 2, 1.0, 0.7, None]:
        if use.sum() < 6 or len(set(j[match][use])) != use.sum():
            raise ValueError("Insufficient unique Gaia matches")
        mat = np.linalg.lstsq(a[use], obs[use], rcond=None)[0]
        res = np.linalg.norm(a @ mat - obs, axis=1)
        if limit is not None:
            use &= res < limit
    if np.linalg.norm(mat[:2] - np.eye(2)) > 0.04 or not np.isfinite(mat).all():
        raise ValueError("Implausible Gaia transformation")
    if deep:
        # Check that the target prediction does not depend on one star.
        if np.linalg.matrix_rank(a[use]) < 3:
            raise ValueError("Degenerate Gaia geometry")
        leverage = np.sum(a[use] * np.linalg.pinv(a[use]).T, axis=1)
        if np.max(leverage) >= 0.99 or np.sqrt(np.mean(
            (res[use] / (1 - leverage))**2
        )) > 1:
            raise ValueError("Unstable Gaia leave-one-out fit")
    fit = w.deepcopy()
    fit.wcs.crpix = mat[2] + (w.wcs.crpix - 1 - ref) @ mat[:2] + 1
    fit.wcs.cd = w.wcs.cd @ np.linalg.inv(mat[:2].T)
    fit.wcs.set()
    scale = 3600 * np.sqrt(abs(np.linalg.det(fit.wcs.cd)))
    rms = np.sqrt(np.mean(res[use] ** 2)) * scale
    if not np.isfinite(rms) or rms > 0.2:
        raise ValueError("Poor Gaia registration")
    return fit, scale, int(use.sum()), rms


def measure_slit(s, width_pix):
    """Measure the sky transmission locally, excluding the central object."""
    cy, cx = np.array(s.shape) // 2
    if min(cx, cy) < 150 or not 2 <= width_pix <= 24:
        raise ValueError("Unsupported window or slit width")
    sky = (
        np.median(s[:, cx - 150 : cx - 50], axis=1)
        + np.median(s[:, cx + 50 : cx + 150], axis=1)
    ) / 2
    bg = sky[cy - 80 : cy - 30]
    p = sky - np.median(bg)
    peak = np.argmax(p[cy - 20 : cy + 21]) + cy - 20
    if p[peak] <= max(0, 5 * np.std(bg)):
        raise ValueError("No significant slit in sky profile")
    p /= p[peak]
    lo = np.flatnonzero(p[:peak] < 0.5)[-1]
    hi = np.flatnonzero(p[peak:] < 0.5)[0] + peak
    left = lo + (0.5 - p[lo]) / (p[lo + 1] - p[lo])
    right = hi - (0.5 - p[hi]) / (p[hi - 1] - p[hi])
    if not np.isclose(right - left, width_pix, rtol=0.25):
        raise ValueError("Measured slit width inconsistent with aperture")
    y = np.arange(lo - 4, hi + 5)
    cen = np.average(y, weights=p[y].clip(0))
    return cen, right - left, p, s - sky[:, None]


def direct_shift(o, sub, p, cen, shift, ratio):
    """Cross-check the commanded offset by fitting the transmitted object light."""
    x = o.shape[1] // 2
    y = round(cen)
    yy, xx = np.mgrid[y - 6 : y + 7, x - 20 : x + 21]
    target = sub[yy, xx]
    field = o[y - 50 : y + 50, x - 50 : x + 50] - np.median(
        o[y - 100 : y + 100, x - 100 : x + 100]
    )
    noise = np.std(sub[y - 30 : y - 10, x - 25 : x + 25])
    if target.max() < 5 * noise:
        raise ValueError("Weak through-slit signal")

    def residual(z):
        dx, dy, amp, sigma, bias = z
        model = map_coordinates(
            gaussian_filter(field, sigma), [yy - dy - y + 50, xx - dx - x + 50], order=1
        )
        return (model * amp * p[yy] + bias - target).ravel()

    result = least_squares(
        residual,
        [*shift, ratio, 0.8, 0],
        bounds=(
            [*(shift - 5), ratio * 0.5, 0.1, -300],
            [*(shift + 5), ratio * 2, 4, 300],
        ),
    )
    if not result.success or result.active_mask.any():
        raise ValueError("Inconclusive direct registration")
    return result.x[:2]


def cutouts(o, sub, shift, cen, scale, slit, template):
    """Display all images on the through-slit pixel grid."""
    x, y = o.shape[1] // 2, round(cen)
    yy, xx = np.mgrid[y - 32 : y + 33, x - 32 : x + 33]
    image = map_coordinates(o, [yy - shift[1], xx - shift[0]], order=1)
    reference = None
    if template is not None and slit is not None:
        legacy, lw = template
        sky = slit.all_pix2world(np.c_[xx.ravel(), yy.ravel()], 0)
        uv = lw.all_world2pix(sky, 0)
        sampled = map_coordinates(legacy, uv.T[::-1], order=1).reshape(xx.shape)
        if np.isfinite(sampled).all() and sampled.std() > 0:
            reference = sampled
    extent = np.array([-32.5, 32.5, y - 32.5 - cen, y + 32.5 - cen]) * scale
    return [reference, image, sub[yy, xx]], extent


def sparse_registration(d, w, h, gaia, origin):
    """Review-only rigid fit for sparse windows. Keep the nominal pixel scale."""
    xy = gaia_pixels(w, h, gaia)
    ref = w.all_world2pix([origin], 0)[0]
    stars = peaks(d, deep=True)
    if min(len(xy), len(stars)) < 4:
        raise ValueError("Too few independent stars")
    guess = _offset(stars, xy, 220, 180)
    dist, j = cKDTree(stars).query(xy + guess)
    _, back = cKDTree(xy + guess).query(stars)
    keep = (dist < 4) & (back[j] == np.arange(len(j)))
    keep &= np.linalg.norm(xy - ref, axis=1) > 15
    source = xy[keep] - ref
    if len(source) < 4:
        raise ValueError("Fewer than four reciprocal matches")
    dest = np.array([centroid(d, *p) for p in stars[j[keep]]]) - ref
    scale = 3600 * np.sqrt(abs(np.linalg.det(w.wcs.cd)))

    def solve_rigid(use):
        x, y = source[use], dest[use]
        u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
        rot = u @ vt
        if np.linalg.norm(rot - np.eye(2)) > 0.015:
            raise ValueError("Unstable sparse rotation")
        return rot, y.mean(0) - x.mean(0) @ rot

    use = np.ones(len(source), bool)
    rot, shift = solve_rigid(use)
    if np.ptp(source, axis=0).max() < 150:
        raise ValueError("Sparse stars clustered")
    errors = []
    for i in range(len(source)):
        r, s = solve_rigid(np.arange(len(source)) != i)
        errors.append(np.linalg.norm(source[i] @ r + s - dest[i]))
        if np.linalg.norm(s - shift) * scale > 0.15:
            raise ValueError("Unstable target prediction")
    rms = scale * np.sqrt(np.mean(np.square(errors)))
    if not rms <= 0.2 or max(errors) * scale > 0.35:
        raise ValueError("Sparse cross-validation failed")
    fit = w.deepcopy()
    fit.wcs.crpix = (w.wcs.crpix - 1 - ref) @ rot + ref + shift + 1
    fit.wcs.cd = w.wcs.cd @ rot
    fit.wcs.set()
    return fit, scale, len(source), rms
