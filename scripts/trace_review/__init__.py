"""Provisional ALFOSC 2D diagnostics. No changes to accepted science products."""

import numpy as np

if __package__ == "trace_review":
    import host_lines.search as search
    import nightly_wavelength as calibration
else:
    from ..host_lines import search
    from .. import nightly_wavelength as calibration

ANCHORS, GROUPS, TERRESTRIAL_WINDOWS = (
    search.ANCHORS,
    search.GROUPS,
    search.TERRESTRIAL_WINDOWS,
)
fit_group, spatial_line_check, sum_trace_aperture = (
    search.fit_group,
    search.spatial_line_check,
    search.sum_trace_aperture,
)


def clear_sky(w):
    return np.logical_and.reduce(
        [(w <= lo) | (w >= hi) for lo, hi in TERRESTRIAL_WINDOWS]
    )


def pixel_edges(wave):
    wave = np.asarray(wave, float)
    if (
        wave.ndim != 1
        or len(wave) < 2
        or not np.isfinite(wave).all()
        or np.any(np.diff(wave) <= 0)
    ):
        raise ValueError("Expected finite increasing wavelengths")
    mid = (wave[1:] + wave[:-1]) / 2
    return np.r_[2 * wave[0] - mid[0], mid, 2 * wave[-1] - mid[-1]]
