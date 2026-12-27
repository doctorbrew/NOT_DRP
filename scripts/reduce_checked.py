#!/usr/bin/env python
"""Run an ALFOSC Grism 4 dataset and verify every requested extraction."""
from pathlib import Path
import re
import subprocess
import sys

import click

if __package__:
    from .sky_retry import retry
    from .alfosc_qc import SkyFailure, check_dataset, check_trace
    from .acquisition import automatic
else:
    from sky_retry import retry
    from alfosc_qc import SkyFailure, check_dataset, check_trace
    from acquisition import automatic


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
    capture = Path(dirs[0].strip()) / 'reduction-evidence'
    subprocess.run([sys.executable, str(Path(__file__).with_name('capture_reduction.py')),
                    str(capture), str(out)], check=True)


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
@click.option('--no-sky-retry', is_flag=True, help='Stop after the first failed automatic sky fit.')
@click.option('--no-acquisition', is_flag=True, help='Skip nightly acquisition QA.')
@click.option('--offline', is_flag=True, help='Use cached acquisition references only.')
@logged('Checked extraction', 'dataset', auto_open=True)
def main(dataset, spat, radius, check_only, sky_regions, sky_spacing, boxcar_radius,
         no_acquisition, offline, no_sky_retry=False):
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
        try:
            checked = check_dataset(dataset, spat, radius)
        except SkyFailure as exc:
            if (check_only or no_sky_retry or '-STD-' in dataset.name
                    or any(v is not None for v in (sky_regions, sky_spacing, boxcar_radius))):
                raise
            click.echo(f'{exc}. Checking whether a single sky retry is possible.', err=True)
            checked = retry(dataset, spat, radius, exc, run_dataset, check_dataset)
            click.echo('Sky retry passed extraction checks. Review sky and flux before use.', err=True)
        for raw, (path, trace, sn) in checked.items():
            click.echo(f'{raw} -> {path} {trace} median S/N {sn:.2f}')
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == '__main__':
    main()
