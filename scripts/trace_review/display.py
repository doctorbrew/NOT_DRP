"""Display-only aperture sums on native detector rows.

One rejected sample can invalidate *two* rectified rows, even when the second
interpolation weight is tiny. At negligible wavelength tilt we can show the
native measurements without interpolating in wavelength. Never pass these
arrays to line fits, redshift searches, or coadds.
"""

import numpy as np


def aperture_preview(arrays, extracted, radius, *, extract_bit=False):
    """Sum complete apertures at the trace wavelength, retaining provenance.

    Use the independent, rectified full-mask sky and its common row variance.
    Require all aperture wavelengths to be within 0.1 spectral pixel of the
    trace. A nonzero BPM always rejects the entire row except for the explicit
    EXTRACT-only display trial, enabled after checking BIT08 in the FITS header.
    No masked pixel is interpolated, scaled up or silently replaced.

    full_mask and extract_only are disjoint boolean arrays. Their union
    native marks finite preview rows. tilt_px measures the maximum absolute
    wavelength offset in each aperture in spectral pixels.
    """
    data, ivar, wave, mask = [
        np.asarray(arrays[key]) for key in ("data", "ivar", "wave", "mask")
    ]
    if data.ndim != 2 or any(a.shape != data.shape for a in (ivar, wave, mask)):
        raise ValueError("Detector arrays must share one 2D geometry")
    rows, cols = data.shape
    trace = np.asarray(arrays["trace"], float)
    grid, sky, sky_var, sky_valid = [
        np.asarray(extracted[key])
        for key in ("wave_vacuum", "sky", "sky_variance", "sky_valid")
    ]
    if (
        rows < 2
        or any(a.shape != (rows,) for a in (grid, sky, sky_var, sky_valid, trace))
        or not np.array_equal(trace, extracted["trace"])
        or not np.isfinite(grid + trace).all()
        or not np.all(np.diff(grid) > 0)
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Invalid trace, wavelength grid or aperture radius")

    region = abs(np.arange(cols) - trace[:, None]) <= radius
    n = region.sum(axis=1)
    offset = np.where(region, abs(wave - grid[:, None]), 0).max(axis=1)
    tilt = offset / np.gradient(grid)
    supported = (
        (n > 0)
        & (trace - radius >= 0)
        & (trace + radius <= cols - 1)
        & (tilt <= 0.1)
        & np.asarray(sky_valid, bool)
        & np.isfinite(sky)
        & np.isfinite(sky_var)
        & (sky_var >= 0)
    )
    flagged = region & (mask != 0)
    allowed = ~flagged | ((mask == 256) & bool(extract_bit))
    good = allowed & np.isfinite(data) & np.isfinite(ivar) & (ivar > 0)
    supported &= np.all(~region | good, axis=1)
    used = region & supported[:, None]
    variances = np.divide(1.0, ivar, out=np.zeros(data.shape), where=used)
    variance = variances.sum(axis=1) + n**2 * sky_var
    counts = np.where(used, data, 0).sum(axis=1, dtype=float) - n * sky
    supported &= np.isfinite(counts) & np.isfinite(variance) & (variance > 0)
    rejected = flagged.any(axis=1)
    return dict(
        counts=np.where(supported, counts, np.nan),
        sigma=np.sqrt(np.where(supported, variance, np.nan)),
        full_mask=supported & ~rejected,
        extract_only=supported & rejected,
        native=supported,
        tilt_px=tilt,
    )
