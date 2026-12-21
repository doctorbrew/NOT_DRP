#!/usr/bin/env python
"""Crop a single ALFOSC image into a new FITS file. Bounds are zero-based, end exclusive."""
from pathlib import Path
import re
import click
from astropy.io import fits


def section(value):
    match = re.fullmatch(r'\[\s*(\d+)\s*:\s*(\d+)\s*,\s*(\d+)\s*:\s*(\d+)\s*\]', value)
    if not match:
        raise ValueError(f'Unsupported FITS section {value}')
    x, X, y, Y = map(int, match.groups())
    if x > X or y > Y:
        raise ValueError('Reversed detector sections require manual trimming')
    return x, X, y, Y


def crop(image, output, bounds):
    x, X, y, Y = bounds
    with fits.open(image) as hdus:
        if len(hdus) != 2 or hdus[0].data is not None or not isinstance(hdus[1], fits.ImageHDU):
            raise ValueError('Expected a single image in extension 1')
        height, width = hdus[1].data.shape
        if not (0 <= x < X <= width and 0 <= y < Y <= height):
            raise ValueError('Crop must lie inside the image')
        bx, by = (int(hdus[0].header.get(k, 1)) for k in ('DETXBIN', 'DETYBIN'))
        for hdu in hdus:
            hdr = hdu.header
            for key in list(hdr):
                if re.fullmatch('CRPIX[12][A-Z]?', key):
                    hdr[key] -= x if key[5] == '1' else y
                elif key in ('DETWIN1', 'DETSEC', 'CCDSEC'):
                    a, b, c, d = section(hdr[key])
                    if b-a+1 != width*bx or d-c+1 != height*by:
                        raise ValueError(f'Cannot map {key} to pixels with the stated binning')
                    hdr[key] = f'[{a+x*bx}:{a+X*bx-1},{c+y*by}:{c+Y*by-1}]'
                elif key in ('DATASEC', 'TRIMSEC', 'BIASSEC'):
                    a, b, c, d = section(hdr[key])
                    a, b, c, d = max(1, a-x), min(X, b)-x, max(1, c-y), min(Y, d)-y
                    if a > b or c > d:
                        del hdr[key]
                    else:
                        hdr[key] = f'[{a}:{b},{c}:{d}]'
                elif key.startswith(('LTV', 'LTM', 'DETWIN', 'AMPSEC')) or key.endswith('SEC') and key.startswith(('CCD','DET')):
                    raise ValueError(f'Unsupported image transform {key}')
        hdus[1].data = hdus[1].data[y:Y, x:X].copy()
        hdus[0].header.add_history(f'Cropped {Path(image).name} [{x}:{X}, {y}:{Y}] zero-based')
        hdus.writeto(output, overwrite=False, checksum=True)


@click.command()
@click.argument('images', nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--bounds', nargs=4, type=int, default=(600, 1700, 0, 1800), show_default=True)
def main(images, bounds):
    for image in images:
        output = image.with_name(image.stem + '_trim.fits')
        crop(image, output, bounds)
        click.echo(output)


if __name__ == '__main__':
    main()
