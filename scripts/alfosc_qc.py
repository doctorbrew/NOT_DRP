"""Conservative review thresholds for positive-continuum ALFOSC Grism 4 spectra."""
from pathlib import Path

import numpy as np
from astropy.io import fits


class SkyFailure(ValueError):
    """Potentially recoverable after a complete automatic reduction."""
    def __init__(self, message, missing=()):
        super().__init__(message)
        self.missing = missing


def optical(wave, good):
    """Require coverage across the band, including when entire rows are missing."""
    use = (wave >= 4000) & (wave < 9000)
    if not use.any() or good[use].mean() < 0.90:
        raise ValueError('Less than 90% usable data in 4000-9000 A')
    bins = np.histogram(wave[use & good], bins=np.arange(4000, 9001, 100))[0]
    if np.count_nonzero(bins) < 45:
        raise ValueError('Insufficient wavelength coverage across 4000-9000 A')
    return use & good


def check_trace(hdu, standard=False):
    data = hdu.data
    wave, counts, ivar, mask = (np.asarray(data['OPT_' + key]).ravel()
                                for key in ('WAVE', 'COUNTS', 'COUNTS_IVAR', 'MASK'))
    ok = mask.astype(bool) & np.isfinite(wave) & np.isfinite(counts) & np.isfinite(ivar) & (ivar > 0)
    use = optical(wave, ok)
    if np.any(np.diff(wave[use]) <= 0):
        raise ValueError('Non-monotonic optimal wavelength grid')
    pixel_sn = counts[use] * np.sqrt(ivar[use])
    sn = np.median(pixel_sn)
    if not np.isfinite(sn) or sn <= (10 if standard else 0):
        raise SkyFailure(f'Check extraction, median S/N {sn:.2f}')
    # An oscillating sky fit can have a positive median despite large negative troughs.
    negative = np.mean(pixel_sn < -5)
    if negative > .10:
        raise SkyFailure(f'Check sky subtraction, {negative:.1%} of optical pixels below -5 sigma')
    if standard:
        sky = np.asarray(data['OPT_COUNTS_SKY']).ravel()[use]
        ratio = np.median(np.abs(sky)) / np.median(counts[use])
        if not np.isfinite(ratio) or ratio > 0.10:
            raise ValueError(f'Check bright standard sky subtraction, sky/counts {ratio:.3f}')
    return float(sn)


def check_dataset(dataset, spat, radius):
    """Check exact exposure membership and one user-localized trace per exposure."""
    dataset = Path(dataset)
    expected = []
    scidir = None
    for line in dataset.read_text().splitlines():
        if line.partition('=')[0].strip() == 'scidir':
            scidir = Path(line.partition('=')[2].strip())
        if line.startswith('|'):
            fields = [s.strip() for s in line.split('|')]
            if len(fields) > 2 and fields[2] == 'science':
                expected.append(fields[1])
    if not expected or len(set(expected)) != len(expected) or scidir is None:
        raise ValueError('Expected unique science rows and scidir in generated dataset')
    found = {}
    for path in sorted(scidir.glob('spec1d*.fits')):
        with fits.open(path) as hdus:
            raw = hdus[0].header['FILENAME']
            if raw in found or raw not in expected:
                raise ValueError(f'Duplicate or unexpected extraction for {raw}')
            matches = [h for h in hdus[1:] if h.name.startswith('SPAT')
                       and abs(h.header['SPAT_PIXPOS'] - spat) <= radius]
            if len(matches) != 1:
                raise ValueError(f'{path}: expected one trace within {radius:g} pixels of {spat:g}, found {len(matches)}')
            trace = matches[0]
            sn = check_trace(trace, standard='-STD-' in dataset.name)
            found[raw] = (path, trace.name, sn)
    missing = set(expected) - found.keys()
    if missing:
        raise SkyFailure('Missing spec1d for ' + ', '.join(sorted(missing)), missing)
    return found


def response_grid(hdus):
    wave, zp = (np.asarray(hdus[k].data).squeeze() for k in ('WAVE', 'ZEROPOINT'))
    if (wave.ndim != 1 or len(wave) < 2 or not np.all(np.isfinite(wave))
            or not np.all(np.diff(wave) > 0)):
        raise ValueError('Expected an increasing single response grid')
    if zp.shape != wave.shape or not np.isfinite(zp).all():
        raise ValueError('Missing or invalid response zeropoints')
    key = hdus[0].header
    if key.get('PYP_SPEC') == 'not_alfosc' and key.get('DISPNAME') == 'Grism_4':
        band = (wave >= 4000) & (wave < 9000)
        if not band.any() or np.any(zp[band] <= 0):
            raise ValueError('Invalid optical response')
        sens = hdus['SENS'].data
        w = sens['SENS_FLUXED_STD_WAVE'].ravel()
        f = sens['SENS_FLUXED_STD_FLAM'].ravel()
        v = sens['SENS_FLUXED_STD_FLAM_IVAR'].ravel()
        mask = sens['SENS_FLUXED_STD_MASK'].ravel().astype(bool)
        ok = mask & np.isfinite(f) & np.isfinite(v) & (v > 0)
        if 'SENS_STD_MODEL_FLAM' in sens.names:
            model = sens['SENS_STD_MODEL_FLAM'].ravel()
            use = optical(w, ok & np.isfinite(model) & (model > 0))
            residual = np.percentile(abs(f[use] / model[use] - 1), 90)
            if residual > 0.10:
                raise ValueError(f'Standard/model absolute residual P90 {residual:.1%} exceeds 10%')
        else:
            optical(w, ok)
    return wave
