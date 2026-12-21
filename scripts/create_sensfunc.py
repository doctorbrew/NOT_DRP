#!/usr/bin/env python
"""Stage and validate standard-star responses before publishing them."""
from pathlib import Path
import subprocess
import tempfile

import click
import numpy as np
from astropy.io import fits

if __package__:
    from .apply_fluxcal import read_response, setup
    from .alfosc_qc import check_trace
    from .nightly_hook import logged
else:
    from apply_fluxcal import read_response, setup
    from alfosc_qc import check_trace
    from nightly_hook import logged


def validate_candidate(frame, candidate):
    """Reuse the library checks and verify the source of the response."""
    _, config, stamp, _, _ = read_response(candidate)
    with fits.open(frame) as source, fits.open(candidate) as response:
        hdr = source[0].header
        if config != setup(hdr) or not np.isclose(stamp, hdr['MJD'], atol=1e-5, rtol=0):
            raise ValueError('Response setup or time differs from the standard')
        if config[0] == 'not_alfosc' and response[0].header['DECKER'] != hdr['DECKER']:
            raise ValueError('Response slit differs from the standard')
        if config[:2] == ('not_alfosc', 'Grism_4'):
            wave = response['SENS'].data['SENS_WAVE'].ravel()
            traces = [h for h in source[1:] if h.name.startswith('SPAT')
                      and 'OPT_WAVE' in h.columns.names
                      and np.array_equal(h.data['OPT_WAVE'].ravel(), wave)]
            if len(traces) != 1:
                raise ValueError('Cannot identify a unique extracted standard from the response grid')
            sn = check_trace(traces[0], standard=True)
            click.echo(f'Checked {traces[0].name} median S/N {sn:.2f}')


def generate(frame, overwrite=False):
    mjd = float(fits.getval(frame, 'MJD'))
    if not np.isfinite(mjd):
        raise ValueError('Invalid MJD')
    dest = Path('sens') / f'{mjd:.7f}-{frame.name}'
    dest.parent.mkdir(exist_ok=True)
    if dest.exists() and not overwrite:
        raise click.ClickException(f'{dest} already exists')
    click.echo(f'{frame} -> {dest}')
    with tempfile.TemporaryDirectory(dir=dest.parent.resolve()) as tmp:
        candidate = Path(tmp) / dest.name
        subprocess.run(['pypeit_sensfunc', '-s', str(Path('etc/sensfunc.par').resolve()),
                        str(frame.resolve()), '-o', candidate.name], cwd=tmp, check=True)
        validate_candidate(frame, candidate)
        if overwrite:
            candidate.replace(dest)
        else:
            # Same filesystem. Publish the entire file without clobbering a concurrent writer.
            dest.hardlink_to(candidate)
        for pdf in candidate.parent.glob('*.pdf'):
            pdf.replace(dest.parent / pdf.name)
    return dest


@click.command()
@click.argument('day')
@click.option('--standard', help='Exact standard name after DAY-STD- in the science directory.')
@click.option('--overwrite', is_flag=True, help='Replace existing responses only after validation.')
@logged('Sensitivity', 'day')
def main(day, standard, overwrite):
    frames = sorted(p for p in Path('sci').glob('*-STD-*/spec1d*.fits')
                    if p.parent.name.startswith(day + '-STD-')
                    and (standard is None or p.parent.name == f'{day}-STD-{standard}'))
    if not frames:
        raise click.ClickException(f'No matching standard spectra for {day}')
    for frame in frames:
        try:
            generate(frame, overwrite)
        except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
            raise click.ClickException(f'{frame}: {exc}') from exc


if __name__ == '__main__':
    main()
