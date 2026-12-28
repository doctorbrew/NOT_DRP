#!/usr/bin/env python
import subprocess
import click
from pathlib import Path
import os
import astropy.table as table
from importlib.metadata import PackageNotFoundError, version
from packaging.version import Version
import tempfile


if __package__:
    from .nightly_hook import logged
    from .trace_selection import select_trace
    from . import telluric_correction
else:
    from nightly_hook import logged
    from trace_selection import select_trace
    import telluric_correction


@click.command()
@click.option('-o', '--output', required = True)
@click.option(      '--objid', default=None)
@click.option('--overwrite', is_flag=True, help="Overwrite an existing coadd")
@click.option('--telluric/--no-telluric', default=True, show_default=True,
              help='Fit a separate PCA telluric correction after coaddition.')
@click.option('--recover-cycles', is_flag=True,
              help='Use permanent rejection on a verified ALFOSC mask cycle.')
@click.argument('spectra', nargs=-1)

@logged('Coaddition', 'spectra')
def main(spectra, output, objid, overwrite, telluric, recover_cycles):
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
        if not overwrite:
            raise ValueError('Destination file already exists!')
        else:
            print('Destination file already exists, but will be overwritten.')
    
    paths = [Path(file).resolve() for file in spectra]
    if len(set(paths)) != len(paths) or Path(output).resolve() in paths:
        raise click.UsageError('Supply distinct input and output files.')
    objids = []
    for path in paths:
        catalogue = table.Table.read(path.with_suffix('.txt'), format='ascii.fixed_width')
        try:
            objids.append(select_trace(catalogue, objid))
        except ValueError as exc:
            raise click.ClickException(f'{path.name}: {exc}') from exc

    recovered = False
    if recover_cycles and len(paths) > 1:
        if __package__:
            from .coadd_qc import stabilize
        else:
            from coadd_qc import stabilize
        recovered = stabilize(list(zip(paths, objids)), output, overwrite)
        if recovered:
            click.echo("Recovered rejection cycle. Review REJCYCLE and REJFINAL in the FITS header.")
    if not recovered:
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
        if len(paths) > 1 and Path(output).is_file():
            try:
                if __package__:
                    from .coadd_qc import record_replay
                else:
                    from coadd_qc import record_replay
                report = record_replay(list(zip(paths, objids)), output)
                if report and report["state"] != "stable":
                    click.echo(f"Rejection replay {report['state']}. Inspect {output}.rejection.json", err=True)
            except Exception as exc:
                click.echo(f"Rejection audit unavailable for {output}: {exc}", err=True)
    if telluric:
        click.echo(f"Fitting tellurics for {output}")
        try:
            result = telluric_correction.fit(output)
        except Exception as exc:
            # A missing grid or failed fit must not invalidate the original coadd.
            click.echo(f"Telluric correction unavailable for {output}: {exc}", err=True)
        else:
            click.echo(f"Telluric fit  {telluric_correction.folder(Path(output)) / result['run']}")
            if result["qc"]["flags"]:
                click.echo("Telluric review  " + ", ".join(result["qc"]["flags"]), err=True)

if __name__ == '__main__':
    main()
