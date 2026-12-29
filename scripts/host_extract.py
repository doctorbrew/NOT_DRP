"""Experimental ALFOSC spatial decomposition. Always write a separate QA product."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.special import betaln


def galaxy_profile(x, width, center, asymmetry):
    dx = x - center
    return np.exp(-4 * np.log(2) * (dx / (width * (1 + asymmetry*np.sign(dx))))**2)


def fit_rows(x, counts, weight, fwhm, beta, host_width, offset=0.0, *, degree=1, covariance=False, host_offset=0., asymmetry=0., neighbours=()):
    """Fit a unit-integral Moffat PSF, extended Gaussian and residual sky plane per row.

    x is distance along the slit from the supplied trace, in detector pixels.
    Return point counts, diagonal variance, reduced chi-square, validity and nuisance terms.
    """
    fw = np.broadcast_to(np.asarray(fwhm, float), (len(x),))
    if (
        not np.all(np.isfinite(fw) & (fw >= 2))
        or not 1.5 <= beta <= 10
        or not np.isfinite(host_width)
        or host_width < 1.6 * fw.max()
        or not np.isfinite(offset)
    ):
        raise ValueError('Require a sampled PSF and a distinctly wider host')
    alpha = fw[:, None] / (2 * np.sqrt(2 ** (1 / beta) - 1))
    # Normalize over the full line, not just the unmasked pixels.
    psf = (1 + ((x - offset) / alpha) ** 2) ** (-beta) / (alpha * np.exp(betaln(0.5, beta - 0.5)))
    host = galaxy_profile(x, host_width, host_offset, asymmetry)
    if degree not in (0, 1, 2):
        raise ValueError('Unsupported background degree')
    design = np.stack([psf, host] + [(x / host_width)**j for j in range(degree + 1)] + list(neighbours), axis=-1)
    npar = design.shape[-1]
    good = np.isfinite(counts) & np.isfinite(weight) & (weight > 0) & np.isfinite(x)
    w = np.where(good, weight, 0.0)
    y = np.where(good, counts, 0.0)
    design[~good] = 0.0
    transpose = (design * w[..., None]).swapaxes(1, 2)
    normal = transpose @ design
    valid = (
        (good.sum(1) >= 0.65 * x.shape[1])
        & (np.sum(np.where(good, psf, 0.0), axis=1) > 0.65)
        & (np.linalg.cond(normal) < 1e8)
    )
    cov = np.linalg.inv(np.where(valid[:, None, None], normal, np.eye(npar)))
    pars = cov @ (transpose @ y[..., None])
    residual = y - (design @ pars)[..., 0]
    chi2 = (w * residual**2).sum(1) / np.maximum(good.sum(1) - npar, 1)
    result = (pars[:, 0, 0], cov[:, 0, 0], chi2, valid, pars[:, 1:, 0])
    return (*result, cov) if covariance else result


def extract(spec1d, spec2d, trace, fwhm, beta=3.4, host_width=32.0, offset=0.0):
    """Return a review-only trial and sensitivity tests. Widths are in pixels at 6000 A."""
    if not np.isfinite(fwhm) or not 2.5 <= fwhm <= 15 or abs(offset) > fwhm:
        raise ValueError('Check acquisition FWHM and offset in pixels')
    with fits.open(spec1d) as one, fits.open(spec2d) as two:
        h = one[0].header
        for key in ('FILENAME', 'TARGET', 'MJD', 'EXPTIME', 'PYP_SPEC', 'BINNING', 'DISPNAME'):
            if h[key] != two[0].header[key]:
                raise ValueError(f'Exposure mismatch in {key}')
        if (h['PYP_SPEC'], h['DISPNAME'], h['BINNING']) != ('not_alfosc', 'Grism_4', '1,1'):
            raise ValueError('Only unbinned ALFOSC Grism 4 is supported')
        if not trace.startswith('SPAT') or sum(u.name == trace for u in one) != 1:
            raise ValueError('Select one exact trace ID')
        obj = one[trace]
        if obj.header['DET'] != 'DET01':
            raise ValueError('Expected DET01')

        def field(name):
            return obj.data[name].ravel().copy()

        wave, center, counts, flux, ivar, mask = map(
            field, ('OPT_WAVE', 'TRACE_SPAT', 'OPT_COUNTS', 'OPT_FLAM', 'OPT_FLAM_IVAR', 'OPT_MASK')
        )
        use = mask.astype(bool) & np.isfinite(wave + center + counts + flux + ivar) & (ivar > 0)
        use &= (counts != 0) & (wave >= 3500) & (wave <= 9300)
        rows = np.flatnonzero(use)
        if not rows.size or np.any(np.diff(wave[rows]) <= 0):
            raise ValueError('Missing or unordered optical wavelength solution')
        # Use the exposure's existing response, retaining its mask. Never fit a photometric scale.
        response = flux[rows] / counts[rows]
        if not np.all(np.isfinite(response) & (response > 0)):
            raise ValueError('Invalid flux calibration')
        pix = np.rint(center[rows]).astype(int)[:, None] + np.arange(-32, 33)
        shape = two['DET01-SCIIMG'].data.shape
        if shape[0] != len(wave) or pix.min() < 0 or pix.max() >= shape[1]:
            raise ValueError('Spatial window outside matching detector')

        def image(name):
            data = two['DET01-' + name].data
            if data.shape != shape:
                raise ValueError('Mismatched 2D dimensions')
            return data[rows[:, None], pix]

        wave2d = image('WAVEIMG')
        if not np.all(np.abs(wave2d[:, 32] - wave[rows]) < 1.0):
            raise ValueError('Trace and 2D wavelength solution disagree')
        w = np.where(
            (image('BPMMASK') == 0) & (abs(wave2d - wave[rows, None]) < 1.0), image('IVARMODEL'), 0.0
        )
        image_counts = image('SCIIMG').astype(float) - image('SKYMODEL')
        x = pix - center[rows, None]
        width = fwhm * (wave[rows] / 6000.0) ** (-0.2)
        out = fits.Header()
        for key in ('FILENAME', 'TARGET', 'MJD', 'EXPTIME', 'PYP_SPEC', 'BINNING', 'DISPNAME'):
            out[key] = h[key]
        out['QAONLY'] = True
        out['SHA1D'] = hashlib.sha256(Path(spec1d).read_bytes()).hexdigest()
        out['SHA2D'] = hashlib.sha256(Path(spec2d).read_bytes()).hexdigest()
        out['TRACEID'] = trace
        out['PSFFWHM'] = (fwhm, 'Spatial FWHM at 6000 A [pixel]')
        out['PSFBETA'] = beta
        out['PSFOFF'] = offset
        out['HOSTFWHM'] = (host_width, 'Gaussian extended profile [pixel]')
        out.add_history('Independent spatial fits. No photometric scaling. Conditional variances.')
        out.add_history('Inputs: ' + Path(spec1d).name + ' and ' + Path(spec2d).name)
        product = fits.HDUList([fits.PrimaryHDU(header=out)])
        for label, scale, size, shift in [
            ('POINT', 1, 1, 0),
            ('NARROW', 0.85, 1, 0),
            ('BROAD', 1.15, 1, 0),
            ('COMPACT', 1, 0.8, 0),
            ('EXTENDED', 1, 1.25, 0),
            ('LEFT', 1, 1, -1),
            ('RIGHT', 1, 1, 1),
            ('CONSTANT', 1, 1, 0),
            ('QUADRATIC', 1, 1, 0),
        ]:
            degree = {'CONSTANT': 0, 'QUADRATIC': 2}.get(label, 1)
            amp, var, chi2, ok, nuisance, cov = fit_rows(
                x, image_counts, w, width * scale, beta, host_width * size, offset + shift,
                degree=degree, covariance=True
            )
            var = var * response**2
            val = amp * response
            ok &= (var > 0) & np.isfinite(val + var + chi2)
            if not ok.any():
                raise ValueError('No constrained spatial fits')
            inv = np.divide(1.0, var, out=np.zeros_like(var), where=ok)
            cols = [
                fits.Column(name='wave', format='D', unit='Angstrom', array=wave[rows]),
                fits.Column(
                    name='flux',
                    format='D',
                    unit='10**-17 erg s-1 cm-2 Angstrom-1',
                    array=np.where(ok, val, np.nan),
                ),
                fits.Column(name='ivar', format='D', array=inv),
                fits.Column(name='mask', format='L', array=ok),
                fits.Column(name='chi2red', format='D', array=np.where(ok, chi2, np.nan)),
            ]
            # Nuisance coefficients are native counts per spatial pixel, not slit-integrated flux.
            # Propagate units for the mixed flux / native-count covariance.
            cols.extend([
                fits.Column(name='host_peak_var', format='D', array=np.where(ok, cov[:, 1, 1], np.nan)),
                fits.Column(name='point_host_cov', format='D', array=np.where(ok, cov[:, 0, 1] * response, np.nan)),
            ])
            for j, key in enumerate(('host_peak', 'sky_intercept', 'sky_gradient', 'sky_quadratic')[:degree + 2]):
                values = nuisance[:, j] / (host_width * size)**max(0, j-1)
                cols.append(fits.Column(name=key, format='D', array=np.where(ok, values, np.nan)))
            table = fits.BinTableHDU.from_columns(cols, name=label)
            table.header['FITRAD'] = (32, 'Fit half-width in spatial pixels')
            table.header['NREJROW'] = int(len(wave) - ok.sum())
            table.header['PSFFWHM'] = fwhm * scale
            table.header['PSFOFF'] = offset + shift
            table.header['HOSTFWHM'] = host_width * size
            table.header['BGDEG'] = degree
            if label == 'POINT':
                # Inject a different PSF into the actual image. Difference from
                # the original fit isolates profile mismatch at fixed weights.
                for stretch in (0.85, 1.0, 1.15):
                    alpha = width[:, None]*stretch/(2*np.sqrt(2**(1/beta)-1))
                    add = (1+((x-offset)/alpha)**2)**(-beta)/(alpha*np.exp(betaln(.5,beta-.5)))
                    recovered = fit_rows(x, image_counts+1000*add, w, width, beta, host_width, offset)[0]
                    table.header[f'INJ{round(stretch*100)}'] = float(np.median((recovered-amp)[ok])/1000)
            product.append(table)
        product.append(
            fits.BinTableHDU.from_columns(
                [
                    fits.Column(name=k, format=fmt, array=a[rows])
                    for k, fmt, a in [
                        ('wave', 'D', wave),
                        ('flux', 'D', flux),
                        ('ivar', 'D', ivar),
                        ('mask', 'L', mask),
                    ]
                ],
                name='ORIGINAL',
            )
        )
        return product


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec1d')
    parser.add_argument('spec2d')
    parser.add_argument('trace')
    parser.add_argument('output')
    parser.add_argument(
        '--fwhm', required=True, type=float, help='Independent stellar width in pixels at 6000 A'
    )
    parser.add_argument('--beta', type=float, default=3.4)
    parser.add_argument('--host-width', type=float, default=32.0)
    parser.add_argument('--offset', type=float, default=0.0)
    args = vars(parser.parse_args())
    output = args.pop('output')
    extract(**args).writeto(output, checksum=True)
