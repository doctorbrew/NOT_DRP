"""Conservative review thresholds for positive-continuum ALFOSC Grism 4 spectra."""

import numpy as np


def optical(wave, good):
    """Require coverage across the band, including when entire rows are missing."""
    use = (wave >= 4000) & (wave < 9000)
    if not use.any() or good[use].mean() < 0.90:
        raise ValueError('Less than 90% usable data in 4000-9000 A')
    bins = np.histogram(wave[use & good], bins=np.arange(4000, 9001, 100))[0]
    if np.count_nonzero(bins) < 45:
        raise ValueError('Insufficient wavelength coverage across 4000-9000 A')
    return use & good
