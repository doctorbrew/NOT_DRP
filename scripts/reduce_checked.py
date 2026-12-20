#!/usr/bin/env python
"""Run an ALFOSC Grism 4 dataset and verify every requested extraction."""
from pathlib import Path
import re
import subprocess

import click
import numpy as np
from astropy.io import fits

if __package__:
    from .alfosc_qc import optical
    from .acquisition import automatic
else:
    from alfosc_qc import optical
    from acquisition import automatic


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
        raise ValueError(f'Check extraction, median S/N {sn:.2f}')
    # An oscillating sky fit can have a positive median despite large negative troughs.
    negative = np.mean(pixel_sn < -5)
    if negative > .10:
        raise ValueError(f'Check sky subtraction, {negative:.1%} of optical pixels below -5 sigma')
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
        raise ValueError('Missing spec1d for ' + ', '.join(sorted(missing)))
    return found


def sky_config(text, regions=None, spacing=1.0, boxcar_radius=None):
    """Only modify the simple, single-setup files emitted by create_datasets."""
    if not re.search(r'(?m)^spectrograph\s*=\s*not_alfosc\s*$', text) or 'name: Grism_4\n' not in text:
        raise ValueError('This sky preset requires NOT/ALFOSC Grism 4')
    if text.count('setup read') != 1 or re.search(r'(?m)^\s*\[reduce\]', text):
        raise ValueError('Expected a generated dataset without existing reduce settings')
    if spacing not in (0.6, 0.8, 1.0):
        raise ValueError('Choose a sky spacing of 0.6, 0.8 or 1.0 pixel')
    settings = f'[reduce]\n    [[skysub]]\n        bspline_spacing = {spacing:.1f}\n'
    if regions is not None:
        last = 0.
        for pair in regions.split(','):
            if not re.fullmatch(r'\d+(?:\.\d+)?:\d+(?:\.\d+)?', pair):
                raise ValueError('Specify comma-separated sky ranges in slit percentages')
            lo, hi = map(float, pair.split(':'))
            if not last <= lo < hi <= 100:
                raise ValueError('Use sorted, disjoint sky ranges within 0 to 100')
            last = hi
        settings += f'        user_regions = {regions}\n'
    if boxcar_radius is not None:
        if boxcar_radius not in (1.5, 2.5):
            raise ValueError('Choose a boxcar radius of 1.5 or 2.5 arcsec')
        settings += f'    [[extraction]]\n        boxcar_radius = {boxcar_radius:.1f}\n'
    return text.replace('setup read', settings + '\nsetup read')


def run_dataset(dataset, regions=None, spacing=None, boxcar_radius=None):
    text = dataset.read_text()
    out = dataset.with_suffix('.sky.pypeit')
    if spacing is None:
        spacing = 1.0 if '-STD-' in dataset.name else 0.6
    configured = sky_config(text, regions, spacing, boxcar_radius)
    click.echo(f'Sky spacing {spacing:.1f} pixel, regions {regions or "automatic"}')
    dirs = re.findall(r'(?m)^scidir[ \t]*=[ \t]*(.+)$', text)
    if len(dirs) != 1 or any(Path(dirs[0].strip()).glob('spec*.fits*')):
        raise ValueError('Use a fresh science directory to avoid stale products')
    with out.open('x') as stream:
        stream.write(configured)
    subprocess.run(['run_pypeit', str(out)], check=True)


if __package__:
    from .nightly_hook import logged
else:
    from nightly_hook import logged


@click.command()
@click.argument('dataset', type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option('--spat', required=True, type=float, help='Expected trace position in spatial pixels.')
@click.option('--radius', default=4., type=click.FloatRange(min=0, min_open=True), show_default=True)
@click.option('--check-only', is_flag=True, help='Validate existing outputs without running PypeIt.')
@click.option('--sky-spacing', type=click.Choice(['0.6', '0.8', '1.0']),
              help='B-spline spacing in pixels. Defaults to 1.0 for standards, 0.6 for science.')
@click.option('--boxcar-radius', type=click.Choice(['1.5', '2.5']),
              help='Boxcar extraction radius in arcsec. Leave unset for the instrument default.')
@click.option('--sky-regions', help='Reviewed sky ranges in slit percent, e.g. 5:42,58:95.')
@click.option('--no-acquisition', is_flag=True, help='Skip nightly acquisition QA.')
@click.option('--offline', is_flag=True, help='Use cached acquisition references only.')
@logged('Checked extraction', 'dataset', auto_open=True)
def main(dataset, spat, radius, check_only, sky_regions, sky_spacing, boxcar_radius,
         no_acquisition, offline):
    """Reduce a generated Grism 4 dataset and verify its extracted spectra."""
    if check_only and (sky_regions is not None or sky_spacing is not None or boxcar_radius is not None):
        raise click.UsageError('Sky settings require a new reduction')
    try:
        if not check_only:
            if not no_acquisition and '-STD-' not in dataset.name:
                paths = re.findall(r'(?m)^\s*path[ \t]+(.+)$', dataset.read_text())
                if len(paths) == 1:
                    automatic(paths[0].strip(), offline)
                else:
                    click.echo('Acquisition QA requires one raw data path', err=True)
            run_dataset(dataset, sky_regions, float(sky_spacing) if sky_spacing else None,
                        float(boxcar_radius) if boxcar_radius else None)
        for raw, (path, trace, sn) in check_dataset(dataset, spat, radius).items():
            click.echo(f'{raw} -> {path} {trace} median S/N {sn:.2f}')
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == '__main__':
    main()
