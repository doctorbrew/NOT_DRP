"""Review-only calibrated 2D companion. No upload or coadd calibration."""

import numpy as np
from astropy.io import fits
from . import pixel_edges


def rebin(wave, flux, var, valid, grid):
    """Integrate pixel overlaps. Reject any output bin without full support."""
    edges = pixel_edges(wave)
    dest = pixel_edges(grid)
    widths = np.diff(dest)
    # Subdivide at every input and output edge, then accumulate by output bin.
    union = np.unique(np.r_[edges, dest])
    mid = (union[1:] + union[:-1]) / 2
    i, j = [np.searchsorted(b, mid) - 1 for b in (edges, dest)]
    ok = (i >= 0) & (i < len(wave)) & (j >= 0) & (j < len(grid))
    i, j, span = i[ok], j[ok], np.diff(union)[ok]
    keep = valid[i] & np.isfinite(flux[i] + var[i]) & (var[i] > 0)
    i, j, span = i[keep], j[keep], span[keep]

    def total(value):
        return np.bincount(j, weights=value, minlength=len(grid))

    full = abs(total(span) - widths) < 1e-7 * widths
    return np.where(full, total(span * flux[i]) / widths, np.nan), np.where(
        full, total(span**2 * var[i]) / widths**2, np.nan
    )


def response(data):
    """Use the exact per-bin response applied to the saved boxcar."""
    w = data["BOX_WAVE"].astype(float)
    ok = (
        data["BOX_MASK"].astype(bool)
        & (data["BOX_FLAM_IVAR"] > 0)
        & (data["BOX_COUNTS"] != 0)
    )
    r = np.divide(
        data["BOX_FLAM"], data["BOX_COUNTS"], out=np.full_like(w, np.nan), where=ok
    )
    ok &= np.isfinite(w + r) & (r > 0)
    return w, np.where(ok, r, np.nan)


def export(a, meta, spec, output, inputs):
    """Validate against saved fractional BOX counts and flux before writing."""
    with fits.open(spec) as one:
        obj = one[meta["trace"]]
        radius = obj.header["BOX_R_PIX"]
        rows = slice(meta["first_row"], meta["first_row"] + len(a["trace"]))
        d = obj.data[rows]
        if "BOX_FLAM" not in d.names:
            raise ValueError("Unfluxed boxcar")
        w, r = response(d)
        header = one[0].header
        hdr = fits.Header(
            {
                k: header[k]
                for k in ("FILENAME", "TARGET", "EXPTIME", "MJD", "DISPNAME", "DECKER")
            }
        )
    grid = np.linspace(*np.array(meta["arc_range_A"]) * meta["velocity_factor"], len(w))
    # BOX_WAVE can be invalid on masked rows. Never bridge a missing response.
    use = np.isfinite(r)
    if use.sum() < 100 or not np.all(np.diff(w[use]) > 0):
        raise ValueError("Insufficient supported box response")
    trace_wave = (
        np.array(
            [
                np.interp(t, np.arange(len(row)), row)
                for t, row in zip(a["trace"], a["wave"])
            ]
        )
        * meta["velocity_factor"]
    )
    if np.max(abs(w[use] - trace_wave[use])) > 1:
        raise ValueError("Box wavelength mismatch")
    w = np.where(use, w, trace_wave)
    pixel_edges(w)
    sub = a["data"].astype(float) - a["sky"]
    good = (a["mask"] == 0) & (a["ivar"] > 0) & np.isfinite(sub + a["ivar"])
    x = np.arange(sub.shape[1])
    center = a["trace"][:, None]
    weights = np.clip(
        np.minimum(x + 0.5, center + radius) - np.maximum(x - 0.5, center - radius),
        0,
        1,
    )
    valid = use & np.all(good | (weights == 0), axis=1)
    box = (weights * sub).sum(1) * r
    if valid.sum() < 100 or not np.allclose(
        box[valid], d["BOX_FLAM"][valid], rtol=2e-4, atol=1e-6
    ):
        raise ValueError("Saved sky does not reproduce the matched box extraction")
    flux = np.full_like(sub, np.nan)
    var = flux.copy()
    native = a["wave"] * meta["velocity_factor"]
    for j, col in enumerate(native.T):
        if not np.all(np.diff(col) > 0):
            continue
        factor = np.interp(col, w, r, left=np.nan, right=np.nan)
        ok = good[:, j] & np.isfinite(factor) & (factor > 0)
        v = np.divide(factor**2, a["ivar"][:, j], out=np.full_like(w, np.nan), where=ok)
        flux[:, j], var[:, j] = rebin(col, sub[:, j] * factor, v, ok, grid)
    # Independently integrate the final rectified product and compare with
    # a flux-conserving remap of the 1D spectrum on complete common bins.
    ref, _ = rebin(w, d["BOX_FLAM"], np.ones_like(w), valid, grid)
    centers = np.interp(grid, w, a["trace"])[:, None]
    wt = np.clip(
        np.minimum(x + 0.5, centers + radius) - np.maximum(x - 0.5, centers - radius),
        0,
        1,
    )
    extracted = np.where(wt > 0, wt * flux, 0).sum(1)
    paired = np.isfinite(ref + extracted)
    if paired.sum() < 100:
        raise ValueError("No common rectified support")
    error = float(
        np.sum(abs(extracted[paired] - ref[paired])) / np.sum(abs(ref[paired]))
    )
    if not np.isfinite(error) or error > 0.05:
        raise ValueError("Rectified box discrepancy exceeds 5 percent")
    hdr.update(
        QAONLY=True,
        TRACEID=meta["trace"],
        SHA1D=inputs["spec"],
        SHA2D=inputs["image"],
        BUNIT="1E-17 erg / (s cm2 Angstrom)",
        CTYPE1="LINEAR",
        CUNIT1="pix",
        CRVAL1=0.0,
        CDELT1=1.0,
        CRPIX1=1.0,
        CTYPE2="WAVE",
        CUNIT2="Angstrom",
        CRVAL2=grid[0],
        CDELT2=grid[1] - grid[0],
        CRPIX2=1.0,
        SPECSYS={
            "observed": "TOPOCENT",
            "heliocentric": "HELIOCEN",
            "barycentric": "BARYCENT",
        }[meta["velocity_type"]],
        SKYMODEL="PypeIt",
        BOXDIFF=error,
    )
    hdr["PLACEMNT"] = meta.get("placement") or "See acquisition"
    if meta.get("placement"):
        hdr["HISTORY"] = (
            "Target is the requested pointing. Source association unverified."
        )
    hdr.add_history("SCIIMG - SKYMODEL. Per-exposure BOX_FLAM / BOX_COUNTS response.")
    hdr.add_history("Vacuum. No telluric correction. Diagonal raw variance only.")
    fits.HDUList(
        [
            fits.PrimaryHDU(flux, header=hdr),
            fits.ImageHDU(var, name="VARIANCE"),
            fits.ImageHDU(np.isfinite(flux).astype("u1"), name="VALID"),
        ]
    ).writeto(output, checksum=True)
    return dict(common_bins=int(paired.sum()), fractional_L1=error, qa_only=True)
