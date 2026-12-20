#!/usr/bin/env python
"""Choose a compatible long-slit response before invoking PypeIt."""
from pathlib import Path
import subprocess
import shutil
import tempfile
import re
import click
import numpy as np
from astropy.io import fits
from astropy.time import Time

if __package__:
    from .alfosc_qc import optical
else:
    from alfosc_qc import optical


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


def setup(header):
    # PYP_SPEC distinguishes arms. A standard can use a wider slit.
    keys = ('PYP_SPEC', 'DISPNAME', 'BINNING')
    if not all(str(header.get(key, '')).strip() for key in keys):
        raise ValueError('Missing spectrograph, disperser or binning')
    return tuple(header[key] for key in keys)


def read_response(path):
    with fits.open(path) as hdus:
        hdr = hdus[0].header
        stamp = Time(hdr['DATE-OBS']).mjd
        if hdr.get('PYP_SPEC') == 'not_alfosc':
            slit_width(hdr)
        wave = response_grid(hdus)
        if 'SENS' in hdus and 'SENS_STD_MODEL_FLAM' not in hdus['SENS'].columns.names:
            click.echo(f'{path}: model unavailable, residual check omitted', err=True)
        return path, setup(hdr), stamp, wave[0], wave[-1]


def load_sens_lib(directory='sens'):
    library = []
    for path in sorted(Path(directory).glob('*.fits')):
        try:
            library.append(read_response(path))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            click.echo(f'Skipping {path} ({exc})', err=True)
    return library


def slit_width(header):
    match = re.fullmatch(r'Slit_(\d+(?:\.\d+)?)', str(header.get('DECKER', '')))
    if not match or float(match[1]) <= 0:
        raise ValueError('Expected ALFOSC DECKER of the form Slit_1.0')
    return float(match[1])


def select_response(frame, library, max_hours, *, partial=False):
    with fits.open(frame) as hdus:
        hdr = hdus[0].header
        key = setup(hdr)
        grids = []
        usable = False
        valid_grids = []
        for hdu, prefix in _spectra(hdus):
            wave = hdu.data[prefix + 'WAVE']
            positive = wave > 1
            grids.append(wave[positive])
            if prefix + 'MASK' in hdu.columns.names:
                positive &= hdu.data[prefix + 'MASK'].astype(bool)
            if partial:
                positive &= hdu.data[prefix + 'COUNTS_IVAR'] > 0
            valid_grids.append(wave[positive & np.isfinite(wave)])
            usable |= bool(valid_grids[-1].size)
        if not usable:
            raise ValueError(f'No usable wavelengths in {frame}')
        wave = np.concatenate(grids)
        lo, hi = wave.min(), wave.max()
        candidates = []
        rejected = []
        for path, config, stamp, blue, red in library:
            age = abs(hdr['MJD'] - stamp) * 24
            if key != config:
                reason = 'setup mismatch'
            elif not np.isfinite(age) or age > max_hours:
                reason = f'{age:.2f} h from exposure'
            elif partial and not all(_supported(w, blue, red).any() for w in valid_grids if w.size):
                reason = 'no usable overlap for one or more extractions'
            elif not partial and not (blue <= lo and red >= hi):
                reason = f'response spans {blue:.1f}–{red:.1f} A'
            elif key[0] == 'not_alfosc' and slit_width(fits.getheader(path)) < slit_width(hdr):
                reason = 'standard slit narrower than science slit'
                click.echo(f'Skipping {path}: {reason}', err=True)
            else:
                candidates.append(path)
                continue
            rejected.append(f'{path} ({reason})')
    if not candidates:
        reasons = ', '.join(rejected) or 'no usable response files'
        raise click.ClickException(f'No compatible response for {frame} {key} '
                                   f'({lo:.1f}–{hi:.1f} A, {max_hours:g} h limit). {reasons}')
    if len(candidates) > 1:
        choices = ', '.join(map(str, candidates))
        raise click.ClickException(f'Multiple responses for {frame}. Select one with --sensfile: {choices}')
    return candidates[0]


def _spectra(hdus):
    for hdu in hdus[1:]:
        if isinstance(hdu, fits.BinTableHDU):
            for prefix in ('OPT_', 'BOX_'):
                if prefix + 'WAVE' in hdu.columns.names:
                    yield hdu, prefix


def _supported(wave, blue, red):
    return np.isfinite(wave) & (wave > 1) & (wave >= blue) & (wave <= red)


def _prepare_copy(source, path, blue, red):
    with fits.open(source, memmap=False) as hdus:
        for hdu, prefix in _spectra(hdus):
            wave = hdu.data[prefix + 'WAVE']
            keep = _supported(wave, blue, red)
            # PypeIt interpolates every wavelength above 1 even when MASK is false.
            # Only the temporary file uses its zero-wavelength sentinel.
            if np.any((wave > 1) & ~keep):
                wave[~keep] = 0.
                hdu.data[prefix + 'MASK'][~keep] = False
        hdus.writeto(path)


def _restore_grid(source, path, response, blue, red):
    with fits.open(source) as raw, fits.open(path, mode='update', memmap=False) as hdus:
        for original, prefix in _spectra(raw):
            hdu = hdus[original.name]
            data = hdu.data
            wave = original.data[prefix + 'WAVE']
            supported = _supported(wave, blue, red)
            if not np.array_equal(data[prefix + 'WAVE'][supported], wave[supported]):
                raise ValueError(f'Unexpected wavelength change in {original.name}')
            data[prefix + 'WAVE'][:] = wave
            flux, err, ivar = (data[prefix + k] for k in ('FLAM', 'FLAM_SIG', 'FLAM_IVAR'))
            valid = (supported & original.data[prefix + 'MASK'].astype(bool)
                     & data[prefix + 'MASK'].astype(bool) & np.isfinite(flux)
                     & np.isfinite(err) & (err > 0) & np.isfinite(ivar) & (ivar > 0))
            key = prefix[:3]
            outside = (wave > 1) & ~supported
            hdu.header[key+'NOUT'] = (int(outside.sum()), 'Outside response range')
            # PypeIt uses the extraction mask when building its wavelength grid.
            # Preserve strict-mode sampling on fully covered extractions.
            if outside.any():
                data[prefix + 'MASK'][:] = valid
                for field in (flux, err, ivar):
                    field[~supported] = 0.
            if not valid.any():
                if np.any(original.data[prefix + 'MASK']):
                    raise ValueError(f'No calibrated pixels for {source} {original.name} {prefix}')
                # Fully masked secondary trace. Never manufacture usable limits.
                continue
            hdu.header[key+'WMIN'] = (float(wave[valid].min()), 'First usable wavelength [Angstrom]')
            hdu.header[key+'WMAX'] = (float(wave[valid].max()), 'Last usable wavelength [Angstrom]')
        header = hdus[0].header
        header['SENSBLUE'] = (float(blue), 'Response lower limit [Angstrom]')
        header['SENSRED'] = (float(red), 'Response upper limit [Angstrom]')
        header.add_history(f'NOT_DRP partial coverage, no extrapolation. Response {response.name}')


def calibrate_copies(frames, entry, destination):
    """Publish a new directory only after every staged spectrum passes validation."""
    response, _, _, blue, red = entry
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp)
        products = work / 'spectra'
        products.mkdir()
        pairs = []
        for source in frames:
            path = products / source.name
            _prepare_copy(source, path, blue, red)
            pairs.append((path.relative_to(work), response.resolve()))
            catalogue = source.with_suffix('.txt')
            if catalogue.is_file():
                shutil.copyfile(catalogue, path.with_suffix('.txt'))
        config = work / 'flux.para'
        write_config(config.open('x'), pairs)
        subprocess.run(['pypeit_flux_calib', config.name], cwd=work, check=True)
        for source in frames:
            _restore_grid(source, products / source.name, response, blue, red)
        if destination.exists():
            raise FileExistsError(destination)
        products.rename(destination)


def write_config(config, pairs):
    with config:
        config.write('[fluxcalib]\nextinct_correct=True\nextrap_sens=False\n'
                     'flux read\nfilename | sensfile\n')
        for frame, response in pairs:
            config.write(f'{frame} | {response}\n')
        config.write('flux end\n')


if __package__:
    from .nightly_hook import logged
else:
    from nightly_hook import logged


@click.command()
@click.argument('frames', nargs=-1, required=True)
@click.option('--max-hours', type=click.FloatRange(min=0, min_open=True), default=12., show_default=True)
@click.option('--sensfile', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help='Use only this response, subject to all compatibility and quality checks.')
@click.option('--dry-run', is_flag=True, help='Show matches without modifying spectra.')
@click.option('--partial-dir', type=click.Path(file_okay=False, path_type=Path),
              help='Calibrate copies on supported wavelengths only. Requires --sensfile and a new directory.')
@logged('Flux calibration', 'frames')
def main(frames, max_hours, sensfile, dry_run, partial_dir):
    try:
        library = [read_response(sensfile)] if sensfile else load_sens_lib()
        if partial_dir is not None:
            if not sensfile or library[0][1][:2] != ('not_alfosc', 'Grism_4'):
                raise click.UsageError('Partial calibration requires an explicit ALFOSC Grism 4 --sensfile')
            frames = list(map(Path, frames))
            if partial_dir.exists() or len({p.name for p in frames}) != len(frames):
                raise click.UsageError('Use a new directory and distinct input basenames')
            for frame in frames:
                select_response(frame, library, max_hours, partial=True)
                click.echo(f'{frame} -> {partial_dir / frame.name} (response {library[0][3]:.1f}–{library[0][4]:.1f} A)')
            if not dry_run:
                calibrate_copies(frames, library[0], partial_dir)
            return
        pairs = [(frame, select_response(frame, library, max_hours)) for frame in frames]
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc
    for frame, response in pairs:
        click.echo(f'{frame} -> {response}')
    if dry_run:
        return
    counter = 0
    while True:
        path = Path(f'fluxcal.{counter}.para')
        try:
            config = path.open('x')
            break
        except FileExistsError:
            counter += 1
    write_config(config, pairs)
    subprocess.run(['pypeit_flux_calib', str(path)], check=True)


if __name__ == '__main__':
    main()
