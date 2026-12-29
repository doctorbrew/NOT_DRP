#!/usr/bin/env python

from   astropy import time
import click
from pathlib import Path
if __package__:
    from .spectrum_inputs import contributors, read_spectrum
    from . import telluric_correction
else:
    from spectrum_inputs import contributors, read_spectrum
    import telluric_correction
from astropy import table
from astropy.io import fits
import numpy as np
import os

def prepare_spectrum(data):
    """Keep valid extracted pixels and return sorted fluxes with 1-sigma errors."""
    wave_column = 'OPT_WAVE' if 'OPT_WAVE' in data.colnames else 'wave'
    flux_column = 'OPT_FLAM' if 'OPT_FLAM' in data.colnames else 'flux'
    ivar_column = 'OPT_FLAM_IVAR' if 'OPT_FLAM_IVAR' in data.colnames else 'ivar'
    wave, flux, ivar = [
        np.ma.asarray(data[column], dtype=float).filled(np.nan)
        for column in (wave_column, flux_column, ivar_column)
    ]
    good = np.isfinite(wave) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    mask_column = 'OPT_MASK' if wave_column == 'OPT_WAVE' else 'mask'
    if mask_column in data.colnames:
        good &= np.ma.asarray(data[mask_column], dtype=bool).filled(False)
    if not np.any(good):
        raise ValueError('Spectrum contains no valid pixels with positive inverse variance.')
    result = data[good].copy()
    result['err'] = 1.0 / np.sqrt(ivar[good])
    result.sort(wave_column)
    return result, wave_column, flux_column

def create_header(param_file, obs_name, red_name, fname=None, trace=None, parent=None):
    rows = []
    scidir = rawdir = None
    with open(param_file, mode='r') as config:
        for line in config:
            line = line.strip()
            if line.startswith('|'):
                rows.append([item.strip() for item in line.strip('|').split('|')])
            elif line.startswith('scidir'):
                scidir = line.split('=', 1)[1].strip()
            elif line.startswith('path '):
                rawdir = line.split(maxsplit=1)[1]
    table_pypeit = table.Table(rows=rows[1:], names=rows[0])
    table_pypeit = table_pypeit[table_pypeit['frametype'] == 'science']
    for column in ('mjd', 'exptime'):
        table_pypeit[column] = table_pypeit[column].astype(float)

    # Sanity check: Reduction includes only data of 1 object and 1 setup

    if any(len(np.unique(table_pypeit[column])) != 1
           for column in ('target', 'decker', 'dispname')):
        raise ValueError('Dataset contains observations of multiple objects or observing modes.')

    inputs = contributors(fname, trace, scidir, parent)
    if parent and fits.getheader(fname).get('TELSHA'):
        telluric_correction.check_placement(Path(rawdir), inputs)
    table_pypeit = table_pypeit[np.isin(table_pypeit['filename'], list(inputs))]
    if len(table_pypeit) != len(inputs) or set(table_pypeit['filename']) != set(inputs):
        raise ValueError('Missing or duplicated science exposures in dataset')
    table_pypeit.sort('mjd')
    for row in table_pypeit:
        hdr = inputs[row['filename']][0]
        if (any(hdr[key] != row[key.lower()] for key in ('TARGET', 'DISPNAME', 'DECKER'))
                or abs(hdr['MJD'] - row['mjd']) > 1e-5 or hdr['EXPTIME'] != row['exptime']):
            raise ValueError('Spectrum and dataset metadata disagree')
    first = table_pypeit['filename'][0]
    header_orig = fits.getheader(Path(rawdir) / first)
    header_pypeit, header_pypeit_2, name = inputs[first]
    reduction_history = fits.getheader(fname).get('HISTORY', [])

    # Build the header

    comments                  = {}
    if __package__:
        from .identity import export_metadata
    else:
        from identity import export_metadata
    comments.update(export_metadata(rawdir, inputs, fname))
    comments['REQUESTED'] = table_pypeit['target'][0]
    comments['OBJECT'] = 'UNIDENTIFIED' if comments['UPLOAD']=='BLOCKED' else comments['REQUESTED']
    comments['RAUNIT'] = 'hourangle'
    comments['DECUNIT'] = 'deg'

    # Object properties

    comments['RA']            = header_orig['OBJRA']
    comments['DEC']           = header_orig['OBJDEC']
    comments['EQUINOX']       = header_orig['OBJEQUIN']
    comments['RADECSYS']      = header_orig['RADECSYS']
    comments['OBJPMRA']       = header_orig['OBJPMRA']
    comments['OBJPMDEC']      = header_orig['OBJPMDEC']

    # Facility details

    comments['OBSERVATORY']   = header_orig['OBSERVAT']
    comments['TELESCOPE']     = 'NOT'
    comments['LON-OBS']       = header_pypeit['LON-OBS']
    comments['LAT-OBS']       = header_pypeit['LAT-OBS']
    comments['ALT-OBS']       = header_pypeit['ALT-OBS']
    comments['INSTRUMENT']    = 'ALFOSC'
    comments['DETECTOR']      = header_orig['DETNAME']
    comments['CHIPID']        = header_orig['CHIPID']

    # Observation details

    comments['DATE-OBS']      = time.Time(min(table_pypeit['mjd']), format='mjd').isot
    comments['JD']            = np.round(time.Time(min(table_pypeit['mjd']), format='mjd').jd, 5)
    comments['MJD']           = np.round(min(table_pypeit['mjd']), 5)
    comments['EXPTIME']       = table_pypeit['exptime'][0]
    comments['NCOMBINE']      = len(table_pypeit)
    comments['INTTIME']       = np.sum(table_pypeit['exptime'])
    comments['SLIT']          = np.unique(table_pypeit['decker'])[0]
    comments['DISERPER']      = np.unique(table_pypeit['dispname'])[0]
    comments['BINNING']       = header_pypeit['BINNING']
    comments['AIRMASS_START'] = header_pypeit['AIRMASS']
    comments['DETWIN1']       = header_orig['DETWIN1']

    # Observing program
    comments['PROPID']        = header_orig['PROPID']
    comments['PROPTITL']      = header_orig['PROPTITL']
    comments['NOT_OBSERVER']  = header_orig['OBSERVER']
    comments['HOME_OBSERVER'] = 'Jesper Sollerman, {}'.format(obs_name)
    comments['REDUCER']       = red_name
    comments['GROUPID']       = header_orig['GROUPID']
    comments['BLOCKID']       = header_orig['BLOCKID']

    # Pipeline details
    comments['PIPELINE']      = 'PypeIt v{}'.format(header_pypeit['VERSPYP'])
    comments['WLENSYSTEM']    = 'vacuum'
    comments['FLUX_FACTOR']   = '1e-17'
    comments['EXTENSION'] = trace or 'OneSpec'
    if trace:
        comments['WAVE_RMS_PX'] = header_pypeit_2['WAVE_RMS']
        comments['PSF_FWHM_PX'] = header_pypeit_2['FWHM']
    if parent:
        comments['COADD_PARENT'] = Path(parent).name
    for i, raw in enumerate(table_pypeit['filename'], 1):
        comments[f'INPUT_{i}'] = f'{raw} {inputs[raw][2]}'

    for ii in range(len(reduction_history)):
        comments['HISTORY {}'.format(ii)] = reduction_history[ii]

    return comments
    

if __package__:
    from .nightly_hook import logged
else:
    from nightly_hook import logged


@click.command()
@click.argument('fname', nargs=1, required=True)
@click.argument('param_file', nargs=1, required=True)
@click.option('--objid', default=None)
@click.option('--obs-name', default='Avinash Singh')
@click.option('--red-name', default='Avinash Singh')
@click.option('--wlen-min', type=float, default=4000)

@click.option('--coadd-parent', type=click.Path(exists=True), help='Original OneSpec for telluric output.')
@click.option('--telluric', is_flag=True, help='Export the verified correction for this original coadd.')
@click.option('--no-plot', is_flag=True, help='Write only the ASCII products.')
@logged('ASCII export', 'param_file')
def main(fname, param_file, wlen_min, obs_name, red_name, objid, coadd_parent=None, no_plot=False, telluric=False):
    correction = None
    if telluric:
        if coadd_parent or objid is not None:
            raise click.UsageError('Pass the original coadd alone with --telluric.')
        coadd_parent = fname
        fname = telluric_correction.export_product(coadd_parent)
    data, trace = read_spectrum(fname, objid)
    if 'telluric' in data.colnames:
        if not coadd_parent:
            raise click.UsageError('Supply --coadd-parent or run --telluric on the original coadd.')
        if fits.getheader(fname).get('TELSHA') or Path(fname).name == 'pypeit_raw.fits':
            if not telluric and Path(fname).resolve() != telluric_correction.export_product(coadd_parent):
                raise click.ClickException('Use the current bounded telluric correction.')
            correction = Path(fname)
    header = create_header(param_file, obs_name, red_name, fname, trace, coadd_parent)
    if correction:
        header['TELCORR'] = 'PypeIt PCA 6000-9000 Angstrom'
        header['TEL_SHA256'] = telluric_correction.digest(correction)
        header['PARENT_SHA256'] = telluric_correction.digest(Path(coadd_parent))

    # Create output files

    data, wave_column, flux_column = prepare_spectrum(data)
    waves = [3000, 3250, 3500, 3850, wlen_min]

    for x in waves:

        # Get the data with lambda >= lambda_cut
        mask_good   = data[wave_column] >= x
        
        t = table.Table([data[wave_column][mask_good], data[flux_column][mask_good], data['err'][mask_good]], names=('wave', 'flux', 'err'))
        t.meta['comments']  = list([key + '=' +  str(header[key]) for key in list(header.keys())]) + ['COLUMNS: WAVE FLUX FLUX_ERR']

        new_fname = os.path.basename(fname).replace('.fits', ('_'+trace if trace else '')+'_' + str(int(x)) + '.ascii')
        if correction:
            new_fname = correction.parent / new_fname
        t.write(new_fname, format='ascii.no_header', overwrite=True)

    if no_plot:
        return

    if __package__:
        from .plot_style import savefig_light, set_plotparams
    else:
        from plot_style import savefig_light, set_plotparams
    from matplotlib import pyplot as plt
    wave, flux = data[wave_column], data[flux_column]
    # Keep the full range visible even when the blue response diverges.
    window = (wave >= wlen_min) & (wave <= 9000)
    count = 2 if np.any(window) and not np.all(window) else 1
    fig, axes = plt.subplots(count, 1, squeeze=False, figsize=(13, count*5), layout='constrained')
    for index, ax in enumerate(axes[:, 0]):
        use = window if index else slice(None)
        ax.plot(wave[use], flux[use], color='xkcd:dodger blue', lw=1)
        if not index:
            for cutoff in waves:
                ax.axvline(cutoff, lw=1, color='0.5', ls='--')
            ax.set_title('Full extraction and blue cutoffs')
        else:
            ax.set_title(rf'Inspection window, {wlen_min:g}--9000 $\mathrm{{\AA}}$')
        ax.set_ylabel(r'$F_\lambda$ ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$ \AA$^{-1}$)')
        set_plotparams(ax, xticks=(1000, 200), yticks=None)
    ax.set_xlabel(r'Vacuum wavelength ($\mathrm{\AA}$)')
    savefig_light(fig, correction.with_suffix('') if correction else Path(fname).stem)
    plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
