"""Combine independent PyNOT extractions on the first exposure's grid."""
import numpy as np


def interpolate(wave, flux, error, grid):
    """Propagate diagonal variances through interpolation without bridging bad pixels."""
    if wave.ndim != 1 or flux.shape != wave.shape or error.shape != wave.shape:
        raise ValueError('Expected matching 1D wavelength, flux and uncertainty arrays')
    if len(wave) < 2 or not np.isfinite(wave).all() or np.any(np.diff(wave) <= 0):
        raise ValueError('Expected finite, strictly increasing wavelengths')
    j = np.searchsorted(wave, grid).clip(1, len(wave)-1)
    fraction = (grid - wave[j-1]) / (wave[j] - wave[j-1])
    good = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    valid = ((fraction >= 0) & (fraction <= 1) & (good[j-1] | (fraction == 1))
             & (good[j] | (fraction == 0)))
    # An exact sample does not depend on either neighbouring pixel.
    f = np.where(good, flux, 0)
    e = np.where(good, error, 0)
    value = (1-fraction)*f[j-1] + fraction*f[j]
    sigma = np.hypot((1-fraction)*e[j-1], fraction*e[j])
    return np.where(valid, value, np.nan), np.where(valid, sigma, np.nan)


def coadd(epochs):
    """Return flux, conditional 1-sigma errors and fitted multiplicative factors.

    Assumes independent input pixels. Output bins may be correlated. Errors do
    not include uncertainty in the fitted relative normalizations.
    """
    if 'Epoch 1' not in epochs:
        raise ValueError('Provide Epoch 1 as the reference spectrum')
    grid = np.ma.asarray(epochs['Epoch 1']['WAVE'], dtype=float).filled(np.nan)
    numerator, weight = np.zeros_like(grid), np.zeros_like(grid)
    scales = {}
    for key in ['Epoch 1'] + [name for name in epochs if name != 'Epoch 1']:
        wave, flux, error = [np.ma.asarray(epochs[key][col], dtype=float).filled(np.nan)
                             for col in ('WAVE', 'FLUX', 'ERR')]
        # PyNOT marks rejected samples True, opposite to the PypeIt good-pixel mask.
        if 'MASK' in epochs[key].keys():
            bad = np.ma.asarray(epochs[key]['MASK'], dtype=bool).filled(True)
            if bad.shape != wave.shape:
                raise ValueError(f'Inconsistent MASK for {key}')
            error = np.where(bad, np.nan, error)
        flux, error = interpolate(wave, flux, error, grid)
        if key == 'Epoch 1':
            ref, referr = flux, error
            scale = 1.
        else:
            use = ((grid > 4000) & (grid < 9000) & np.isfinite(ref) &
                   np.isfinite(flux) & (flux != 0))
            ratio = ref[use] / flux[use]
            sigma = np.hypot(referr[use], ratio * error[use]) / np.abs(flux[use])
            if not len(ratio):
                raise ValueError(f'No valid 4000–9000 A overlap for {key}')
            scale = np.average(ratio, weights=1 / sigma**2)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f'Invalid normalization for {key}')
        scales[key] = scale
        valid = np.isfinite(error) & (error > 0)
        if len(epochs) == 1:
            if not valid.any():
                raise ValueError('No valid samples')
            return flux, error, scales
        w = (scale * error[valid])**-2
        numerator[valid] += scale * flux[valid] * w
        weight[valid] += w
    valid = weight > 0
    if not valid.any():
        raise ValueError('No valid samples')
    out = np.full_like(grid, np.nan)
    err = np.full_like(grid, np.nan)
    out[valid] = numerator[valid] / weight[valid]
    err[valid] = 1 / np.sqrt(weight[valid])
    return out, err, scales


def read_epochs(inputs):
    """Load one selected object per exposure, preferring its own header."""
    from pathlib import Path
    from astropy.io import fits
    from astropy.table import Table

    epochs, headers, seen = {}, [], set()
    for path, ext in inputs:
        path = Path(path).resolve()
        if path in seen:
            raise ValueError(f'Duplicate exposure file {path.name}')
        seen.add(path)
        with fits.open(path, memmap=False) as hdus:
            obj = hdus[ext]
            header = hdus[0].header.copy()
            header.update(obj.header)
            for key in ('TCSTGT', 'TELESCOP', 'INSTRUME', 'ALAPRTNM', 'ALGRNM'):
                if not str(header.get(key, '')).strip():
                    raise ValueError(f'Missing {key} in {path.name}')
                if headers and header[key] != headers[0][key]:
                    raise ValueError(f'Inconsistent {key} in {path.name}')
            duration = float(header['EXPTIME'])
            if not np.isfinite(duration) or duration <= 0:
                raise ValueError(f'Invalid EXPTIME in {path.name}')
            headers.append(header)
            epochs[f'Epoch {len(headers)}'] = Table.read(obj)
    if not headers:
        raise ValueError('Select at least one extraction')
    return epochs, headers
