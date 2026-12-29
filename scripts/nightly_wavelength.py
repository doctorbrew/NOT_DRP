"""Read the actual ALFOSC lamp solution and measure residual sky shifts, without correcting spectra."""

from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.optimize import curve_fit

# Same oxygen features as EFOSpec, converted to vacuum with PypeIt's optical convention.
AIR = np.array([5577.338, 6300.304, 6363.776])
S2 = (1e4 / AIR) ** 2
OXYGEN = AIR * (1 + 0.05792105 / (238.0185 - S2) + 0.00167918 / (57.362 - S2))
IONS = (
    "ArI HgI KrI NeI XeI CdI ZnI HeI FeI FeII ThAr OH Unknown XX1 CuI ArII ThI".split()
)


def arc_path(root, image):
    h = fits.getheader(image, "DET01-SCIIMG")
    folder = Path(h["CLBS_DIR"]).name
    name = h["CLBS_WAVECALIB"]
    if (
        not folder
        or folder in (".", "..")
        or Path(name).name != name
        or not name.startswith("WaveCalib")
    ):
        raise ValueError("Invalid WaveCalib reference")
    return root / "calibs" / folder / name


def read_arc(path, image):
    with fits.open(path) as hdus:
        ids = hdus["SPAT_IDS"].data.ravel()
        if len(ids) != 1:
            raise ValueError("Expected one ALFOSC slit")
        prefix = f"SPAT_ID-{ids[0]}_"
        fit = hdus[prefix + "WAVEFIT"]
        solution = hdus[prefix + "PYPEITFIT"]
        if not solution.header.get("SUCCESS"):
            raise ValueError("Arc fit failed")
        pix, wave, ions, x, y = [
            fit.data[k].ravel().copy()
            for k in ("pixel_fit", "wave_fit", "ion_bits", "wave_soln", "spec")
        ]
        good = solution.data["gpm"].ravel().astype(bool)
        if not (
            len(pix) == len(wave) == len(ions) == len(good)
            and len(x) == len(y)
            and good.any()
            and np.all(np.diff(x) > 0)
            and np.isfinite(wave + pix).all()
            and np.all((pix >= 0) & (pix <= len(x) - 1))
            and np.allclose(solution.data["yval"].ravel(), wave)
            and np.allclose(solution.data["xval"].ravel() * fit.header["XNORM"], pix)
        ):
            raise ValueError("Inconsistent lamp fit arrays")
        saved = fits.getdata(image, "DET01-WAVESOL")
        key = "SpatID" if "SpatID" in saved.names else "SpatOrderID"
        if (
            len(saved) != 1
            or saved[key][0] != ids[0]
            or saved["Nlin"][0] != good.sum()
            or not np.allclose(
                [saved[k][0] for k in ("minWave", "maxWave", "RMS")],
                [x[0], x[-1], fit.header["RMS"]],
                rtol=1e-6,
            )
        ):
            raise ValueError("Lamp solution disagrees with spec2d")
    residual = np.interp(pix, np.arange(len(x)), x) - wave
    lines = [
        dict(
            ion=next(
                (ion for j, ion in enumerate(IONS) if bit == 1 << j), f"bit {bit}"
            ),
            pixel=float(p),
            vacuum=float(w),
            residual=float(d),
            used=bool(g),
        )
        for p, w, d, g, bit in zip(pix, wave, residual, good, ions)
    ]
    return dict(
        lines=lines,
        rms_A=float(np.sqrt(np.mean(residual[good] ** 2))),
        rms_px=float(saved["RMS"][0]),
        file=str(path.name),
    ), (x, y, wave, residual, good, lines)


def gaussian(x, base, slope, amp, offset, sigma):
    return base + slope * x + amp * np.exp(-0.5 * ((x - offset) / sigma) ** 2)


def measure_line(delta, observed, residual):
    """Fit a local tilted continuum and emission line. Report weak fits as missing."""
    use = np.isfinite(delta + observed + residual) & (abs(delta) < 30)
    x, y, r = delta[use], observed[use], residual[use]
    if len(x) < 12 or min(sum(x < -15), sum(x > 15)) < 2 or sum(abs(x) < 9) < 3:
        return None
    base = np.median(y[abs(x) > 15])
    try:
        pars, cov = curve_fit(
            gaussian,
            x,
            y,
            p0=[base, 0, max(y.max() - base, 0.1), 0, 6],
            bounds=([-np.inf, -np.inf, 0, -12, 2], [np.inf, np.inf, np.inf, 12, 12]),
            maxfev=3000,
        )
    except (ValueError, RuntimeError, FloatingPointError):
        return None
    _, _, amp, shift, width = pars
    noise = np.std(y - gaussian(x, *pars), ddof=5)
    if (
        not np.isfinite(cov).all()
        or amp <= 8 * noise
        or abs(shift) > 11.9
        or not 2.1 < width < 11.9
        or cov[3, 3] > 4
        or amp <= 0
    ):
        return None
    near = abs(x - shift) < width * 1.5
    if near.sum() < 2:
        return None
    peak = np.max(abs(r[near]))
    return dict(
        offset_A=float(shift),
        fwhm_A=float(2.35482*width),
        formal_error_A=float(np.sqrt(cov[3, 3])),
        residual_fraction=float(peak / amp),
    )


def sky(frame):
    """Off-trace medians from the detector, topocentric vacuum scale."""
    with fits.open(frame["image"]) as hd:
        sci = hd["DET01-SCIIMG"]
        factor = sci.header.get("VEL_CORR")
        if factor is None and sci.header.get("VEL_TYPE") == "observed":
            factor = 1.0
        if factor is None or not 0.998 < factor < 1.002:
            raise ValueError("Missing or invalid velocity factor")
        im = sci.data
        model, wave, mask, ivar = [
            hd["DET01-" + k].data for k in ("SKYMODEL", "WAVEIMG", "BPMMASK", "IVARRAW")
        ]
        if any(z.shape != im.shape for z in (model, wave, mask, ivar)):
            raise ValueError("Mismatched detector arrays")
        col = np.arange(im.shape[1])
        valid = (
            (mask == 0)
            & (ivar > 0)
            & np.isfinite(ivar + im + model + wave)
            & (abs(col - im.shape[1] / 2) < 100)
        )
        with fits.open(frame["spec"]) as spec:
            for name in frame["traces"]:
                trace = spec[name].data["TRACE_SPAT"].reshape(-1, 1)
                if len(trace) != len(im):
                    raise ValueError("Trace length mismatch")
                valid &= abs(col - trace) > max(
                    20, 2 * (spec[name].header.get("FWHM") or 0)
                )
        data = []
        results = []
        for rest in OXYGEN:
            use = valid & (abs(wave - rest * factor) < 32)
            rows = use.sum(axis=1) >= 25

            def collapse(a):
                return np.nanmedian(np.where(use[rows], a[rows], np.nan), axis=1)

            x = collapse(wave) / factor - rest
            y = collapse(im)
            r = collapse(im - model)
            data.append((x, y, r))
            results.append(measure_line(x, y, r))
    flags = []
    if not all(results[:2]):
        flags.append("Insufficient sky anchors")
    else:
        shifts = [m["offset_A"] for m in results[:2]]
        if abs(shifts[0] - shifts[1]) > 3:
            flags.append("Sky anchors disagree")
        if max(map(abs, shifts)) > 3:
            flags.append("Sky shift over 3 A")
    if any(m and m["residual_fraction"] > 0.1 for m in results):
        flags.append("Sky residual over 10 percent")
    return (
        dict(
            lines=[
                dict(vacuum_A=float(w), measurement=m, velocity_kms=float(299792.458*m["offset_A"]/w) if m else None) for w, m in zip(OXYGEN, results)
            ],
            velocity_factor=float(factor),
            flags=flags,
        ),
        data,
    )
