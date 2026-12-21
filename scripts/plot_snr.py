#!/usr/bin/env python
import click
import astropy.io.fits as fits
import numpy as np
from pathlib import Path

def signal_to_noise(data, flux_column, noise_column, ivar=False):
    """Return S/N per pixel, keeping gaps in the plotted trace."""
    flux = np.asarray(data[flux_column], dtype=float)
    noise = np.asarray(data[noise_column], dtype=float)
    good = np.isfinite(flux) & np.isfinite(noise) & (noise > 0)
    prefix = flux_column.split('_')[0].upper()
    mask = prefix + '_MASK' if prefix in ('OPT', 'BOX') else 'mask'
    if mask in data.dtype.names:
        good &= data[mask].astype(bool)
    result = np.full(flux.shape, np.nan)
    if ivar:
        result[good] = flux[good] * np.sqrt(noise[good])
    else:
        result[good] = flux[good] / noise[good]
    return result


@click.command()
@click.option('--wlen-min', type=float, default=4000)
@click.option('--ivar', is_flag=True)
@click.option('--noise-column', default=None, help='Default OPT_FLAM_SIG or OPT_FLAM_IVAR with --ivar.')
@click.option('--flux-column', default='OPT_FLAM')
@click.option('--objid', default=1)
@click.option('--wave-column', default='OPT_WAVE')
@click.argument('fname')
def main(fname, wlen_min, flux_column, wave_column, noise_column, ivar,objid):

    if noise_column is None:
        if flux_column.lower() == 'flux':
            noise_column = 'ivar' if ivar else 'sigma'
        else:
            noise_column = flux_column + ('_IVAR' if ivar else '_SIG')
    with fits.open(fname) as hdu:
        d = hdu[objid].data
        wave = d[wave_column].copy()
        snr = signal_to_noise(d, flux_column, noise_column, ivar)
    idx = np.isfinite(wave) & (wave > wlen_min)
    if not np.any(np.isfinite(snr[idx])):
        raise click.ClickException('No valid S/N pixels above the wavelength limit.')

    from plot_style import savefig_light, set_plotparams
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 6), layout='constrained')
    ax.plot(wave[idx], snr[idx], color='xkcd:dodger blue', lw=1.2)
    ax.set_xlabel(r'Vacuum wavelength ($\mathrm{\AA}$)')
    ax.set_ylabel('Signal-to-noise ratio')
    set_plotparams(ax, xticks=(1000, 200), yticks=None)
    savefig_light(fig, f'{Path(fname).stem}_hdu{objid}_snr')
    plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
