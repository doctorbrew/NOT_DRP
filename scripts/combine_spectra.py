#!/usr/bin/env python
import subprocess
import click
import numpy as np
import os
import astropy.table as table
from importlib.metadata import PackageNotFoundError, version
from packaging.version import Version
import tempfile


@click.command()
@click.option('-o', '--output', required = True)
@click.option(      '--objid', default=None)
@click.option('--overwrite', is_flag=True, help="Overwrite configuration file")
@click.argument('spectra', nargs=-1)

def main(spectra, output, objid, overwrite):
    if not spectra:
        raise click.UsageError('Provide at least one input spectrum.')
    if len(spectra) == 1:
        try:
            pypeit_version = Version(version('pypeit'))
        except PackageNotFoundError as exc:
            raise click.ClickException('PypeIt is not installed; activate the not-drp environment.') from exc
        if pypeit_version < Version('3.0.0'):
            raise click.ClickException('Single-exposure processing requires the supported PypeIt 3.0 environment.')

    if os.path.isfile(output):
        if overwrite == False:
            raise ValueError('Destination file already exists!')
        else:
            print('Destination file already exists, but will be overwritten.')
    
    # find the objid for each input spectrum
    objids = []

    for fname in spectra:

        _objid = objid

        fname_txt = fname.replace('.fits', '.txt')
        cat = table.Table.read(fname_txt, format='ascii.fixed_width')

        cat['objid'] = np.linspace(0, len(cat)-1, len(cat), dtype=int)
        print(cat[['objid', 'slit', 'name', 'spat_pixpos', 'spat_fracpos', 'box_width', 'opt_fwhm', 's2n']])

        if len(cat) > 1 and objid is None:
            # If there is more than 1 
            # We select the center pixel (closest to 250)
            pixpos = cat['spat_pixpos']
            idx_pixpos_middle = np.argmin([np.abs(p-250) for p in pixpos])
            _objid = idx_pixpos_middle

            msg = 'Pypeit extracted multiple spectra. We assume that you want to have the trace closest to y=250 px.capitalize().\n Use the keyword \'--objid\' if this is not your preferred choice.'
            print(msg)
        

        elif len(cat) == 1 and objid is None:
            _objid = 0

        if len(cat) == 0:
            raise click.ClickException('No extracted objects in %s' % fname_txt)
        try:
            index = int(_objid)
        except (ValueError, TypeError):
            if _objid not in cat['name']:
                raise click.ClickException('objid %s not found in catalog %s' % (_objid, fname_txt))
            objids.append(_objid)
        else:
            if not 0 <= index < len(cat):
                raise click.ClickException('objid %s is out of range in %s' % (_objid, fname_txt))
            objids.append(cat['name'][index])
        

    # Keep concurrent runs from sharing or overwriting their input parameter file.
    with tempfile.TemporaryDirectory(prefix='not-drp-coadd-') as tmpdir:
        config = os.path.join(tmpdir, 'combine.par')
        with open(config, 'w') as f:
            f.write('[coadd1d]\n')
            f.write('coaddfile=%s\n' % os.path.abspath(output))
            f.write('\ncoadd1d read\nfilename | obj_id\n')
            for spec, selected_objid in zip(spectra, objids):
                f.write('  %s | %s\n' % (os.path.abspath(spec), selected_objid))
            f.write('coadd1d end\n')
        subprocess.run(['pypeit_coadd_1dspec', config,
                        '--par_outfile', os.path.abspath(output) + '.coadd1d.par'], check=True)

if __name__ == '__main__':
    main()
