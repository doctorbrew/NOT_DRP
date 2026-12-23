# Adapted from EFOSpec bce179d for NOT/ALFOSC.
"""Fixed trace-centred fallback for the independent saved-2D line search.

The wider aperture retains priority. A narrower count sum uses the identical
background, masks and variance treatment, without changing delivered products.
Neither the aperture search nor its thresholds is a calibrated false-alarm test.
"""

from .search import (
    extract_2d_line_spectrum,
    sum_trace_aperture,
    measure_redshift,
    spatial_line_check,
)
from .complex_fit import add_complex_candidate

APERTURE_RADII = (20.0, 10.0)
UNRESOLVED = {"no_host_lines", "no_reliable_line_system"}


def _search(extracted, fwhm):
    result = measure_redshift(
        extracted["wave_vacuum"], extracted["counts"], extracted["sigma"], fwhm=fwhm
    )
    if result["solutions"]:
        spatial = spatial_line_check(extracted, result["solutions"][0], fwhm)
        result["spatial_validation"] = spatial
        if result["z"] is not None and not spatial["passed"]:
            result.update(status="spatially_inconsistent", z=None)
    return add_complex_candidate(result, extracted, fwhm)


def search_trace_lines(arrays, fwhm):
    """Try +/-20 then +/-10 pixels only when the wide search is unresolved.

    A candidate, ambiguous system, rejected spatial system or insufficient-data
    result is never replaced by searching apertures until a desired z appears.
    Return every attempted count spectrum for immutable evidence storage.
    """
    trials = []
    summaries = []
    wide = extract_2d_line_spectrum(arrays, radius=APERTURE_RADII[0])
    for radius in APERTURE_RADII:
        extracted = (
            wide if radius == APERTURE_RADII[0] else sum_trace_aperture(wide, radius)
        )
        spectral = _search(extracted, fwhm)
        trials.append(extracted)
        summaries.append(dict(aperture_radius_pixels=radius, spectral=spectral))
        if spectral["status"] not in UNRESOLVED:
            break
    result = dict(spectral)
    # Do not turn visible wide-aperture emission into a claimed nondetection.
    if result["status"] == "no_host_lines" and any(
        s["spectral"]["status"] == "no_reliable_line_system" for s in summaries
    ):
        result["status"] = "no_reliable_line_system"
    result["aperture_search"] = dict(
        selected_radius_pixels=float(extracted["aperture_radius_pixels"]),
        trials=summaries,
        policy="Fixed +/-20 then +/-10 pixels; same masks, sky and significance gates; no spatial-separation requirement",
        uncertainty_scope="Aperture trials are correlated; candidate thresholds are not a global false-alarm probability",
    )
    return result, extracted, trials
