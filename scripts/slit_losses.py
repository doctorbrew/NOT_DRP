"""Diagnostic ALFOSC slit throughput for the observed core and requested position. No flux or wavelength edits."""

from pathlib import Path

import erfa
import numpy as np
from astropy.coordinates import EarthLocation, FK5, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import stdtr

if __package__:
    from .acquisition_catalogs import read_gaia
    from .acquisition_geometry import gaia_pixels, peaks
else:
    from acquisition_catalogs import read_gaia
    from acquisition_geometry import gaia_pixels, peaks


def moffat_transmission(width, offset, fwhm, beta):
    """Fraction of a normalized circular Moffat passing an infinitely long slit.

    All distances use the same units. Integrating out the along-slit coordinate
    gives a Student t density with 2*beta-2 degrees of freedom.
    """
    w, y, f, b = np.broadcast_arrays(width, offset, fwhm, beta)
    if not np.all(np.isfinite([w, y, f, b])) or np.any((w <= 0) | (f <= 0) | (b <= 1)):
        raise ValueError("Require finite offset, positive width and FWHM, and beta > 1")
    nu = 2 * b - 2
    scale = f / (2 * np.sqrt(np.expm1(np.log(2) / b) * nu))
    return stdtr(nu, (w / 2 - abs(y)) / scale) - stdtr(nu, (-w / 2 - abs(y)) / scale)


def slit_losses(
    wave_A,
    *,
    width_as,
    seeing_as,
    beta,
    airmass,
    slit_pa_deg,
    parallactic_deg,
    offset_as=0.0,
    acquisition_airmass=None,
    reference_A=5500.0,
    pressure_hpa=760.0,
    temperature_c=10.0,
    humidity=0.3
):
    """Return displacement, seeing, transmission and lost fraction for ADC-out data.

    Angles east of north. Positive offset is toward slit PA + 90 degrees.
    Use a directed PA for nonzero offsets. The seeing and offset refer to
    reference_A. Airmass is sec(z), humidity a fraction. Broadcast over time.
    """
    wave = np.asarray(wave_A, float)
    x = np.asarray(airmass, float)
    x0 = x if acquisition_airmass is None else np.asarray(acquisition_airmass, float)
    if (
        not np.isfinite(wave).all()
        or np.any((wave < 3000) | (wave > 11000))
        or not 3000 <= reference_A <= 11000
        or not 0 <= humidity <= 1
        or not 0 < pressure_hpa <= 1100
        or not -60 <= temperature_c <= 60
        or not np.all((x >= 1) & (x <= 3))
        or not np.all((x0 >= 1) & (x0 <= 3))
    ):
        raise ValueError(
            "Invalid atmosphere, airmass (1–3) or wavelength (3000–11000 A)"
        )
    tan_z = np.sqrt(x * x - 1)

    def refraction(w):
        a, b = erfa.refco(pressure_hpa, temperature_c, humidity, w / 1e4)
        return np.rad2deg((a + b * tan_z**2) * tan_z) * 3600

    angle = np.deg2rad(np.asarray(parallactic_deg) - slit_pa_deg)
    shift = (refraction(wave) - refraction(reference_A)) * np.sin(angle)
    fwhm = seeing_as * (x / x0) ** 0.6 * (wave / reference_A) ** -0.2
    fraction = moffat_transmission(width_as, offset_as + shift, fwhm, beta)
    return dict(dar_as=shift, fwhm_as=fwhm, transmission=fraction, loss=1 - fraction)


def fit_star(image, x, y):
    """Fit a circular Moffat plus a sloping background around one stellar peak."""
    cut = image[y - 13 : y + 14, x - 13 : x + 14]
    if cut.shape != (27, 27) or not np.isfinite(cut).all() or cut.max() >= 55000:
        return None
    j, i = np.mgrid[-13:14, -13:14]
    border = cut[i * i + j * j > 121]
    bg = np.median(border)
    noise = max(1.0, 1.4826 * np.median(abs(border - bg)))
    amp = cut[13, 13] - bg
    if amp < 12 * noise:
        return None

    def residual(params):
        u, v, f, b, peak, sky, gx, gy = params
        r2 = (i - u) ** 2 + (j - v) ** 2
        psf = (1 + 4 * np.expm1(np.log(2) / b) * r2 / f**2) ** (-b)
        return ((cut - (sky + gx * i + gy * j + peak * psf)) / noise).ravel()

    fit = least_squares(
        residual,
        [0, 0, 5, 3, amp, bg, 0, 0],
        loss="soft_l1",
        bounds=(
            [-2, -2, 1.8, 1.1, 0, -np.inf, -np.inf, -np.inf],
            [2, 2, 14, 12, 3 * amp, np.inf, np.inf, np.inf],
        ),
    )
    u, v, f, b, peak, sky, gx, gy = fit.x
    radius = np.hypot(i - u, j - v)
    core = radius < f
    rms = np.sqrt(np.mean(fit.fun.reshape(cut.shape)[core] ** 2)) * noise / peak
    if not fit.success or fit.active_mask.any() or rms > 0.12 or peak < 12 * noise:
        return None
    return f, b, radius.ravel(), ((cut - sky - gx * i - gy * j) / peak).ravel()


def measure_seeing(image, positions, scale):
    """Use isolated Gaia-matched field stars, excluding the central target."""
    detections = peaks(image)
    if len(detections) < 3:
        raise ValueError("Too few field detections")
    distance, idx = cKDTree(detections).query(positions)
    stars = []
    for k in np.unique(idx[distance < 3]):
        x, y = detections[k]
        if (
            np.linalg.norm([x - image.shape[1] / 2, y - image.shape[0] / 2]) * scale
            < 10
        ):
            continue
        if np.count_nonzero(np.hypot(*(detections - [x, y]).T) < 19) > 1:
            continue
        fit = fit_star(image, x, y)
        if fit is not None:
            stars.append((int(x), int(y), *fit))
    if len(stars) < 3:
        raise ValueError("Fewer than three usable stellar Moffat fits")
    median = np.median([s[2] for s in stars])
    stars = [s for s in stars if abs(s[2] / median - 1) < 0.25]
    if len(stars) < 3:
        raise ValueError("Inconsistent stellar PSFs")
    widths = np.array([s[2] * scale for s in stars])
    seeing = np.median(widths)
    info = dict(
        seeing_as=float(seeing),
        beta=float(np.median([s[3] for s in stars])),
        mad_as=float(np.median(abs(widths - seeing))),
        stars=[
            dict(x=x, y=y, fwhm_as=float(f * scale), beta=float(b))
            for x, y, f, b, _, _ in stars
        ],
    )
    radius = np.concatenate([s[4] for s in stars]) * scale
    profile = np.concatenate([s[5] for s in stars])
    bins = np.arange(0.0, 2.6, 0.12)
    medians = [
        (
            np.median(profile[(radius >= a) & (radius < b)])
            if np.any((radius >= a) & (radius < b))
            else np.nan
        )
        for a, b in zip(bins, bins[1:])
    ]
    return info, ((bins[1:] + bins[:-1]) / 2, medians)


def observed_core(image, slit, visit):
    """Locate the peak admitted by the slit, independent of catalogue position."""
    scale = visit["scale_as_pix"]
    width = visit["sky_slit_fwhm_as"] / scale
    centre = visit["midrow_zero_based"]
    dx, dy = visit["fit_dx_pix"], visit["fit_dy_pix"]
    if image.shape != slit.shape or not np.isfinite([centre, dx, dy, width]).all():
        raise ValueError("Invalid acquisition registration")
    if slit.shape[1] < 201 or scale <= 0 or width <= 0:
        raise ValueError("Invalid slit window or pixel scale")
    # Collapse the slit along its width and estimate background on either side.
    mid = slit.shape[1] // 2
    rows = slit[abs(np.arange(slit.shape[0]) - centre) <= width / 2]
    band = rows[:, mid - 100 : mid + 101].sum(axis=0)
    sky = np.r_[band[:50], band[-50:]]
    band = gaussian_filter1d(band.astype(float) - np.median(sky), 1)
    noise = max(1.0, 1.4826 * np.median(abs(sky - np.median(sky))))
    peaks_x, _ = find_peaks(band, height=8 * noise, prominence=5 * noise)
    central = peaks_x[abs(peaks_x - 100) * scale < 2]
    if len(central) != 1:
        raise ValueError("No unique central through-slit peak")
    slit_x = int(mid + central[0] - 100)

    # Fit the *unclipped* peak on the open frame. A through-slit centroid
    # alone would be biased toward the centre of the aperture.
    x0, y0 = round(slit_x - dx), round(centre - dy)
    patch = image[y0 - 15 : y0 + 16, x0 - 15 : x0 + 16]
    if patch.shape != (31, 31) or not np.isfinite(patch).all():
        raise ValueError("Invalid open acquisition cutout")
    smooth = gaussian_filter(patch.astype(float), 1)
    j, i = np.where(smooth == maximum_filter(smooth, 5))
    match = (abs(i - 15 + x0 + dx - slit_x) * scale < 0.6) & (
        abs(j - 15 + y0 + dy - centre) <= width / 2 + 1
    )
    if match.sum() != 1:
        raise ValueError("No unique open-image peak matching slit light")
    x, y = int(i[match][0]) + x0 - 15, int(j[match][0]) + y0 - 15
    j, i = np.mgrid[-2:3, -2:3]
    samples = image[y + j, x + i]
    basis = np.stack([np.ones_like(i), i, j, i * i / 2, i * j, j * j / 2], axis=-1)
    _, gx, gy, a, b, c = np.linalg.lstsq(
        basis.reshape(-1, 6), samples.ravel(), rcond=None
    )[0]
    hessian = np.array([[a, b], [b, c]])
    if np.linalg.eigvalsh(hessian).max() >= 0 or samples.max() >= 55000:
        raise ValueError("Flat or saturated acquisition peak")
    delta = -np.linalg.solve(hessian, [gx, gy])
    cx, cy = np.array([x, y]) + delta
    offset = (cy + dy - centre) * scale
    if (
        np.linalg.norm(delta) > 1.5
        or abs(offset) > width * scale / 2
        or abs(cx + dx - slit_x) * scale > 0.6
    ):
        raise ValueError("Acquisition peak inconsistent with slit light")

    # Fraction of sky-subtracted broadband light blocked within each circular
    # aperture. Subsample pixels where the circle or the slit cuts a pixel.
    yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
    radius = np.hypot(xx - cx, yy - cy) * scale
    annulus = image[(radius >= 10) & (radius < 20)]
    if annulus.size < 100:
        raise ValueError("Insufficient acquisition sky pixels")
    bg = np.median(annulus)
    scatter = 1.4826 * np.median(abs(annulus - bg))
    if not np.isfinite(bg + scatter) or samples.max() - bg < 10 * max(1, scatter):
        raise ValueError("Weak acquisition peak or missing sky background")
    j, i = np.where(radius < 2 + scale)
    counts = image[j, i] - bg
    # Integrate each vertical chord exactly, sampling across each pixel in x.
    x2 = (i - cx + (np.arange(32)[:, None] + 0.5) / 32 - 0.5) ** 2
    slit_lo, slit_hi = centre - dy - width / 2, centre - dy + width / 2
    aperture_loss = {}
    for radius_as in [1.0, 1.5, 2.0]:
        half = np.sqrt(np.maximum(0, (radius_as / scale) ** 2 - x2))
        lo = np.maximum(j - 0.5, cy - half)
        hi = np.minimum(j + 0.5, cy + half)
        total = np.maximum(0, hi - lo).mean(axis=0) @ counts
        admitted = (
            np.maximum(0, np.minimum(hi, slit_hi) - np.maximum(lo, slit_lo)).mean(
                axis=0
            )
            @ counts
        )
        if not 0 < admitted <= total:
            raise ValueError("Inconclusive aperture photometry")
        aperture_loss[radius_as] = float(1 - admitted / total)
    return dict(
        open_x=float(cx),
        open_y=float(cy),
        slit_x=slit_x,
        offset_as=float(offset),
        pointing_offset_as=float((cy + visit["pointing_dy_pix"] - centre) * scale),
        aperture_loss=aperture_loss,
    )


def match_trace(frame, h, core):
    """Check that the admitted light agrees with a unique science trace."""
    if not frame.get("traces"):
        return None  # Acquisition-only QA before extraction.
    start = int(h["DETWIN1"].split(":")[0].strip("[ "))
    pos = (core["detector_x"] - start + 0.5) / h["DETXBIN"] - 0.5
    tolerance = 0.8 / frame["visit"]["scale_as_pix"] / h["DETXBIN"]
    matches = [
        name
        for name, t in frame["traces"].items()
        if t["pos"] is not None and abs(t["pos"] - pos) < tolerance
    ]
    used = [name for name, t in frame["traces"].items() if t["used"]]
    if len(matches) != 1 or (used and used != matches):
        raise ValueError("Ambiguous or unmatched science trace at slit peak")
    return matches[0]


def wide_seeing(visit, cache, raw):
    """Independent, binned-field seeing proxy for spatial checks only."""
    filename = visit.get("wide")
    if not filename or Path(filename).name != filename or visit["status"] != "INSIDE":
        raise ValueError("No verified wide acquisition")
    path = next((p for p in visit["files"] if p.name == visit["stem"] + "_wide.fits"), None)
    if path is None:
        raise ValueError("Missing wide registration")
    image, h = fits.getdata(path, header=True)
    original = fits.getheader(raw / filename)
    op = fits.getheader(raw / visit["open"])
    age = (Time(op["DATE-OBS"]) - Time(original["DATE-OBS"])).sec
    if (h["FILENAME"] != filename or original["FILENAME"] != filename
            or h["DATE-OBS"] != original["DATE-OBS"] or not 0 < age < 600
            or original["TCSTGT"] != op["TCSTGT"] or original["ALAPRTNM"] != "Open"
            or original["DETXBIN"] != 2 or original["DETYBIN"] != 2):
        raise ValueError("Wide acquisition mismatch")
    w = WCS(h).celestial
    scale = 3600 * np.linalg.norm(w.pixel_scale_matrix, axis=0)
    if not np.allclose(scale, 2 * visit["scale_as_pix"], rtol=.01):
        raise ValueError("Wide plate scale mismatch")
    gaia = cache / ("%.8f_%.8f_gaia.csv" % (visit["ra_deg"], visit["dec_deg"]))
    xy = gaia_pixels(w, h, read_gaia(gaia.read_bytes()))
    info, _ = measure_seeing(image, xy[np.isfinite(xy).all(axis=1)], scale.mean())
    sampling = float(info["seeing_as"] / scale.mean())
    if sampling < 2 or not 1.5 <= info["beta"] <= 10:
        raise ValueError("Undersampled or poorly constrained wide PSF")
    return dict(info, filename=filename, age_s=float(age), sampling_px=sampling,
                airmass=float(original["AIRMASS"]))


def acquisition_psf(visit, cache, raw):
    name = visit["open"]
    if Path(name).name != name or visit["status"] not in ("INSIDE", "OUTSIDE"):
        raise ValueError("Unverified acquisition geometry")
    path = next(
        (p for p in visit["files"] if p.name == visit["stem"] + "_open.fits"), None
    )
    if path is None:
        raise ValueError("Missing registered acquisition FITS")
    gaia = cache / ("%.8f_%.8f_gaia.csv" % (visit["ra_deg"], visit["dec_deg"]))
    op = fits.getheader(raw / name)
    image, h = fits.getdata(path, header=True)
    if (
        h["FILENAME"] != name
        or op["FILENAME"] != name
        or op["ALAPRTNM"] != "Open"
        or op["ADCARM"] != "OUT"
        or h["DATE-OBS"] != op["DATE-OBS"]
    ):
        raise ValueError("Open acquisition mismatch or ADC not confirmed out")
    w = WCS(h).celestial
    if not gaia.is_file():
        raise ValueError("Missing cached Gaia field stars")
    xy = gaia_pixels(w, h, read_gaia(gaia.read_bytes()))
    scale = 3600 * np.linalg.norm(w.pixel_scale_matrix, axis=0)
    if not np.allclose(scale, visit["scale_as_pix"], rtol=0.01):
        raise ValueError("Inconsistent acquisition plate scale")
    info, profile = measure_seeing(image, xy[np.isfinite(xy).all(axis=1)], scale.mean())
    slit_path = path.with_name(visit["stem"] + "_slit.fits")
    slit, sh = fits.getdata(slit_path, header=True)
    if (
        sh["FILENAME"] != visit["slit"]
        or sh["DATE-OBS"] != visit["slit_utc"]
        or sh["DETWIN1"] != h["DETWIN1"]
        or sh["DETXBIN"] != 1
        or sh["DETYBIN"] != 1
    ):
        raise ValueError("Through-slit acquisition mismatch")
    core = observed_core(image, slit, visit)
    core["detector_x"] = int(sh["DETWIN1"].split(":")[0].strip("[ ")) + core["slit_x"]
    info.update(core=core, slit=visit["slit"])
    # Slit is horizontal. Choose the directed PA whose +90 normal points
    # toward increasing detector rows, the sign convention of cross_as.
    east, north = w.pixel_scale_matrix[:, 1]
    pa = np.degrees(np.arctan2(east, north)) - 90
    info.update(
        open=name, acquisition_airmass=op["AIRMASS"], slit_pa_deg=float(pa % 360)
    )
    return (
        info,
        profile,
        (
            path,
            slit_path,
            gaia,
            raw / name,
            path.parent / "report.json",
            Path(__file__),
            Path(__file__).with_name("acquisition_geometry.py"),
        ),
    )


def observing_geometry(h):
    """Five equal-time midpoints. ST (hours) and sec(z) are start values at NOT."""
    if h.get("ADCARM") != "OUT":
        raise ValueError("ADC not confirmed out")
    if h.get("ALAPRORI") != "Horizontal" or not h["EXPTIME"] > 0:
        raise ValueError("Require a horizontal slit and positive exposure time")
    lat = EarthLocation.from_geocentric(
        *(h["OBSGEO-" + k] for k in "XYZ"), unit="m"
    ).lat.rad
    position = SkyCoord(
        h["RA"],
        h["DEC"],
        unit="deg",
        frame=FK5(equinox=Time(h["EQUINOX"], format="jyear")),
    )
    current = position.transform_to(FK5(equinox=Time(h["DATE-OBS"])))
    dec = current.dec.rad
    elapsed = h["EXPTIME"] * np.r_[0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    ha = np.deg2rad(15 * h["ST"] - current.ra.deg + 360 * elapsed / 86164.09)
    cos_z = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
    if (
        np.min(cos_z) <= 0
        or abs(h["AIRMASS"] * cos_z[0] - 1) > 0.02
        or h["AIRMASS"] < 1
    ):
        raise ValueError("Time and pointing inconsistent with recorded airmass")
    x = np.maximum(1.0, h["AIRMASS"] * cos_z[0] / cos_z[1:])
    q = np.rad2deg(
        np.arctan2(np.sin(ha), np.tan(lat) * np.cos(dec) - np.sin(dec) * np.cos(ha))
    )
    return x, q[1:]


def estimate(frame, psf):
    """Use the admitted peak for throughput and retain the target as a comparison."""
    visit = frame["visit"]
    h = fits.getheader(frame["raw"])
    x, q = observing_geometry(h)
    info, profile, inputs = psf
    pa = info["slit_pa_deg"]
    width = visit["sky_slit_fwhm_as"]
    if (
        not abs((pa - h["FIELD"] + 90) % 180 - 90) <= 1
        or not np.isclose(width, visit["width_as"], rtol=0.25)
        or not np.isclose(float(h["ALAPRTNM"].split("_")[1]), visit["width_as"])
    ):
        raise ValueError("Acquisition and science slit geometry inconsistent")
    wave = np.arange(4000.0, 9001.0, 25.0)
    trace = match_trace(frame, h, info["core"])
    offset = info["core"]["offset_as"]
    model = dict(
        reference_A=5500.0, pressure_hpa=760.0, temperature_c=10.0, humidity=0.30
    )
    curve = slit_losses(
        wave,
        width_as=width,
        seeing_as=info["seeing_as"],
        beta=info["beta"],
        acquisition_airmass=info["acquisition_airmass"],
        airmass=x[:, None],
        offset_as=offset,
        slit_pa_deg=pa,
        parallactic_deg=q[:, None],
        **model
    )
    centered = moffat_transmission(width, 0.0, curve["fwhm_as"], info["beta"]).mean(
        axis=0
    )
    requested = moffat_transmission(
        width, visit["cross_as"] + curve["dar_as"], curve["fwhm_as"], info["beta"]
    ).mean(axis=0)
    transmission = curve["transmission"].mean(axis=0)
    dar = curve["dar_as"].mean(axis=0)
    # Sensitivity envelope, not a posterior uncertainty.
    ds = max(.05, np.std([star["fwhm_as"] for star in info.get("stars",[])]) if info.get("stars") else 0)
    dx = max(.05, visit.get("gaia_radial_rms_as",0),abs(offset-info["core"].get("pointing_offset_as",offset)))
    spread = np.max([abs(moffat_transmission(width,offset+i*dx+curve["dar_as"],
                     curve["fwhm_as"]*(1+j*ds/info["seeing_as"]),info["beta"]).mean(axis=0)-transmission)
                     for i in (-1,0,1) for j in (-1,0,1)],axis=0)
    result = dict(
        transmission_spread=spread.tolist(), seeing_step_as=float(ds), offset_step_as=float(dx),
        loss_at_A={
            int(w): float(1 - t)
            for w, t in zip(wave, transmission)
            if w in (4000, 5500, 9000)
        },
        **info,
        **model,
        width_as=width,
        offset_as=offset,
        status=visit["status"],
        trace=trace,
        requested_offset_as=visit["cross_as"],
        requested_transmission=requested.tolist(),
        requested_loss_5500=float(1 - requested[wave == 5500].item()),
        airmass_start=h["AIRMASS"],
        airmass_mid=float(x[2]),
        parallactic_mid_deg=float(q[2]),
        relative_pa_deg=float((q[2] - pa + 90) % 180 - 90),
        wave_A=wave.tolist(),
        dar_as=dar.tolist(),
        transmission=transmission.tolist(),
        centered=centered.tolist(),
        loss=(1 - transmission).tolist()
    )
    return result, profile, inputs
