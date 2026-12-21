#!/usr/bin/env python
"""Stage a nightly archive before publishing its raw files and inventory."""
import datetime
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile
import click
from astropy.io import fits
from astropy.table import Table

KEYS = ('OBJECT DATE-OBS OBS_MODE IMAGETYP FAFLTNM FBFLTNM EXPTIME ALFLTNM '
        'STFLTNM AIRMASS PROPID ALAPRTNM ALGRNM NAXIS1 NAXIS2').split()


def prepare(raw, date, cleanup):
    if datetime.date.fromisoformat(date).isoformat() != date:
        raise ValueError('Expected YYYY-MM-DD')
    archive = raw / f'{date}.zip'
    destination = raw / date
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    with tempfile.TemporaryDirectory(dir=raw) as tmp, ZipFile(archive) as source:
        staged = Path(tmp) / date
        staged.mkdir()
        inventory = []
        extras = []
        for entry in source.infolist():
            if entry.is_dir():
                continue
            path = Path(entry.filename)
            if path.parent not in (Path(date)/'alfosc', Path(date)/'alfosc/calib') or not path.match('A*.fits'):
                extras.append(path)
                continue
            output = staged / path.name
            with source.open(entry) as src, output.open('xb') as dst:
                shutil.copyfileobj(src, dst)
            header = fits.getheader(output)
            inventory.append([path.name] + [str(header.get(key, '')) for key in KEYS])
        if not inventory:
            raise ValueError('No ALFOSC FITS files in the expected archive layout')
        Table(rows=sorted(inventory), names=['FILE'] + KEYS).write(staged/'head.info', format='ascii.fixed_width')
        staged.rename(destination)
    if cleanup and not extras:
        archive.unlink()
    elif extras:
        click.echo(f'Kept archive with {len(extras)} additional files', err=True)
    return destination / 'head.info'


if __package__:
    from .nightly_hook import logged
else:
    from nightly_hook import logged


@click.command()
@click.argument('date')
@click.option('--cleanup', is_flag=True, help='Remove ZIP only after all files have been imported.')
@logged('Archive import', 'date')
def main(date, cleanup):
    click.echo(prepare(Path('raw'), date, cleanup))


if __name__ == '__main__':
    main()
