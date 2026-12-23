"""Read matched ALFOSC detector counts in topocentric vacuum coordinates."""

import re
import numpy as np
from astropy.io import fits
from . import search_trace_lines
from .origin import analyze_origin

if __package__ == "host_lines":
    from trace_review.display import aperture_preview
else:
    from ..trace_review.display import aperture_preview


def detector(spec, image, trace):
    with fits.open(spec) as one, fits.open(image) as two:
        h = one[0].header
        for key in (
            "FILENAME",
            "TARGET",
            "MJD",
            "EXPTIME",
            "PYP_SPEC",
            "BINNING",
            "DISPNAME",
            "DECKER",
        ):
            if h[key] != two[0].header[key]:
                raise ValueError(f"Exposure mismatch in {key}")
        if (h["PYP_SPEC"], h["DISPNAME"], h["BINNING"]) != (
            "not_alfosc",
            "Grism_4",
            "1,1",
        ):
            raise ValueError("Requires unbinned ALFOSC Grism 4")
        if (
            not trace.startswith("SPAT")
            or sum(x.name == trace for x in one) != 1
            or one[trace].header["DET"] != "DET01"
        ):
            raise ValueError("Expected one DET01 trace")
        sci = two["DET01-SCIIMG"]
        factor = sci.header.get(
            "VEL_CORR", 1.0 if sci.header.get("VEL_TYPE") == "observed" else None
        )
        if (
            factor is None
            or not 0.998 < factor < 1.002
            or one[trace].header.get("VEL_CORR", factor) != factor
        ):
            raise ValueError("Invalid velocity correction")
        cal = two["DET01-WAVESOL"].data
        if len(cal) != 1 or f"SLIT{cal['SpatOrderID'][0]:04d}" not in trace:
            raise ValueError("Ambiguous wavelength solution")
        row = cal[0]
        lo, hi = map(float, re.split(r"\s*-\s*", row["IDs_Wave_range"].strip()))
        fwhm = float(row["measured_fwhm"] * row["dWave"])
        if not (
            0 < lo < hi and 2.5 < row["measured_fwhm"] < 12 and 2.5 < row["dWave"] < 5
        ):
            raise ValueError("Invalid arc width or dispersion")
        arrays = {
            k: two["DET01-" + key].data.copy()
            for k, key in dict(
                data="SCIIMG",
                ivar="IVARRAW",
                wave="WAVEIMG",
                mask="BPMMASK",
                sky="SKYMODEL",
            ).items()
        }
        if any(a.shape != sci.data.shape for a in arrays.values()):
            raise ValueError("Mismatched detector images")
        center = one[trace].data["TRACE_SPAT"].ravel().copy()
        if (
            len(center) != len(sci.data)
            or not np.isfinite(center).all()
            or center.min() < 31
            or center.max() > sci.data.shape[1] - 32
        ):
            raise ValueError("Incomplete spatial trace")
        arrays["trace"] = center
        wave = arrays["wave"] / factor
        arrays["wave"] = wave
        x = np.arange(wave.shape[1])
        grid = np.array([np.interp(t, x, w) for t, w in zip(center, wave)])
        rows = np.flatnonzero((grid >= lo) & (grid <= hi))
        if (
            len(rows) < 100
            or np.any(np.diff(rows) != 1)
            or not np.all(np.diff(grid[rows]) > 0)
        ):
            raise ValueError("Insufficient monotonic wavelength coverage")
        spectrum = one[trace].data
        good = spectrum["OPT_MASK"].ravel()[rows].astype(bool)
        delta = spectrum["OPT_WAVE"].ravel()[rows] - grid[rows] * factor
        if good.sum() < 100 or not np.all(np.abs(delta[good]) < 1.0):
            raise ValueError("Trace wavelength disagrees with detector")
        arrays = {k: v[rows] for k, v in arrays.items()}
        scale = float(two["DET01-DETECTOR"].data["platescale"][0])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid spatial scale")
        extract_bit = two["DET01-BPMMASK"].header.get("BIT08") == "EXTRACT"

        return arrays, dict(
            raw=h["FILENAME"],
            target=h["TARGET"],
            trace=trace,
            velocity_factor=factor,
            arc_fwhm_A=fwhm,
            arc_rms_px=float(row["RMS"]),
            arc_range_A=[lo, hi],
            first_row=int(rows[0]),
            scale_as=scale,
            extract_bit=extract_bit,
        )


def measure(spec, image, trace):
    """Run the primary search first. A mask trial cannot replace its result."""
    arrays, record = detector(spec, image, trace)
    spectral, extracted, trials = search_trace_lines(arrays, record["arc_fwhm_A"])
    record.update(
        spectral=spectral,
        physical_origin="unconfirmed",
        accepted_redshift=None,
        wavelength_medium="vacuum",
        reference_frame="topocentric",
    )
    origin, packets = analyze_origin(record, arrays)
    record["origin"] = origin
    samples = {}

    def capture(prefix, attempts, profiles):
        for trial in attempts:
            for field in (
                "wave_vacuum",
                "counts",
                "sigma",
                "valid",
                "expected_aperture_pixels",
                "aperture_pixels",
                "sky",
                "sky_variance",
            ):
                samples[f"{prefix}_{int(trial['aperture_radius_pixels'])}_{field}"] = (
                    trial[field]
                )
        for group, packet in profiles.items():
            for key, values in packet.items():
                samples[f"{prefix}_{group}_{key}"] = values

    capture("primary", trials, packets)
    # PypeIt's extraction rejection is downstream of SCIIMG. Revisit only that
    # single flag in an explicitly separate trial, never CR or detector flags.
    display = extracted
    show = spectral
    record["display"] = "primary"
    if record["extract_bit"] and np.any(arrays["mask"] == 256):
        relaxed = dict(arrays, mask=np.where(arrays["mask"] == 256, 0, arrays["mask"]))
        test, other, alternatives = search_trace_lines(relaxed, record["arc_fwhm_A"])
        location, extra = analyze_origin(dict(spectral=test), relaxed)
        record["mask_trial"] = dict(
            spectral=test, origin=location, diagnostic_only=True
        )
        capture("trial", alternatives, extra)
        if spectral["status"] in {"no_reliable_line_system", "no_host_lines"}:
            display = other
            show = test
            record["display"] = "trial"
    samples.update({k: display[k] for k in ("wave_vacuum", "counts", "sigma", "trace")})
    radius = display["aperture_radius_pixels"]
    preview = aperture_preview(
        arrays, extracted, radius, extract_bit=record["extract_bit"]
    )
    samples.update({"preview_" + key: value for key, value in preview.items()})
    record["preview"] = dict(
        radius_px=radius,
        full_mask=int(preview["full_mask"].sum()),
        extract_only=int(preview["extract_only"].sum()),
        missing=int((~preview["native"]).sum()),
    )
    mid = int(round(np.median(display["trace"])))
    cols = slice(mid - 30, mid + 31)
    samples["image"] = display["rectified_sky_subtracted"][:, cols]
    samples["offset"] = display["spatial_pixel"][cols] - mid
    samples["trace"] = display["trace"] - mid
    record["display_fit"] = representative(show)
    return record, samples


def representative(result):
    """Select one review window without upgrading rejected or ambiguous fits."""
    if result["z"] is not None:
        solution = result["solutions"][0]
        groups = [
            g for g in solution["groups"] if g["group"] in solution["consistent_groups"]
        ]
        return max(groups, key=lambda g: g["snr"])
    rejected = [
        a["fit"]
        for a in result.get("halpha_nii_attempts", [])
        if "fit" in a and not a["fit"]["passed"]
    ]
    if rejected:
        return dict(max(rejected, key=lambda g: g["halpha_snr"]), group="Halpha_NII")
    return None
