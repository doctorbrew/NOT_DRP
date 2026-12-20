from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from subprocess import CalledProcessError
import click
import numpy as np
from click.testing import CliRunner
from astropy.io import fits
from astropy.table import Table
from scripts import apply_fluxcal as flux


class FluxTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.frame = self.root / 'frame.fits'
        self.header = fits.Header(dict(PYP_SPEC='not_alfosc', DISPNAME='Grism_4',
                                       BINNING='1,1', DECKER='Slit_1', MJD=60000.))
        data = Table(dict(OPT_WAVE=[0., 4000., 8000.], OPT_MASK=[False, True, True]))
        fits.HDUList([fits.PrimaryHDU(header=self.header), fits.BinTableHDU(data)]).writeto(self.frame)

    def test_require_setup_age_and_coverage(self):
        key = flux.setup(self.header)
        candidates = [('wrong', ('lris', *key[1:]), 60000, 3000, 9000),
                      ('old', key, 59999, 3000, 9000),
                      ('short', key, 60000, 4500, 9000)]
        with self.assertRaises(click.ClickException):
            flux.select_response(self.frame, candidates, 12)
        candidates.append((self.frame, key, 60000.1, 3500, 9000))
        self.assertEqual(flux.select_response(self.frame, candidates, 12), self.frame)
        with self.assertRaises(click.ClickException):
            flux.select_response(self.frame, candidates + candidates, 12)

    def response(self, name='standard.fits', slit='Slit_1.3', hour=2):
        header = self.header.copy()
        del header['MJD']
        header['DATE-OBS'] = f'2023-02-25T{hour:02d}:00:00'
        header['DECKER'] = slit
        path = self.root / name
        wave = np.arange(3500., 9001., 10.)
        ones = np.ones_like(wave)
        data = Table(dict(SENS_FLUXED_STD_WAVE=[wave], SENS_FLUXED_STD_MASK=[ones > 0],
                          SENS_FLUXED_STD_FLAM=[ones], SENS_FLUXED_STD_FLAM_IVAR=[ones],
                          SENS_STD_MODEL_FLAM=[ones]))
        fits.HDUList([fits.PrimaryHDU(header=header), fits.BinTableHDU(data, name='SENS'),
                      fits.ImageHDU(wave, name='WAVE'),
                      fits.ImageHDU(ones * 16, name='ZEROPOINT')]).writeto(path)
        return path

    def test_read_header_instead_of_filename(self):
        path = self.response()
        self.assertEqual(flux.select_response(self.frame, flux.load_sens_lib(self.root), 12), path)

    def test_engine_failure_stops_command(self):
        runner = CliRunner()
        with runner.isolated_filesystem(), patch.object(flux, 'select_response', return_value='sens.fits'), \
                patch.object(flux.subprocess, 'run', side_effect=CalledProcessError(1, 'flux')) as run:
            result = runner.invoke(flux.main, ['frame.fits'])
            self.assertIsInstance(result.exception, CalledProcessError)
            self.assertTrue(run.call_args.kwargs['check'])

    def test_explicit_response_never_bypasses_checks(self):
        runner = CliRunner()
        good = self.response()
        second = self.response('second.fits', hour=3)
        narrow = self.response('narrow.fits', slit='Slit_0.8')
        stale = self.response('old.fits', hour=18)
        with self.assertRaisesRegex(click.ClickException, 'sensfile'):
            flux.select_response(self.frame, flux.load_sens_lib(self.root), 12)
        for path, code in [(second, 0), (good, 0), (narrow, 1), (stale, 1)]:
            result = runner.invoke(flux.main, ['--dry-run', '--sensfile', str(path), str(self.frame)])
            self.assertEqual(result.exit_code, code, result.output)
        with fits.open(self.frame, mode='update') as hdus:
            hdus[1].data['OPT_WAVE'][0] = 3000.
        with self.assertRaises(click.ClickException):
            flux.select_response(self.frame, [flux.read_response(good)], 12)

    def test_partial_calibration_is_staged_and_preserves_input(self):
        waves = np.array([3300., 3500., 4000., 5000., 9000., 9200.])
        table = Table()
        for k in ('OPT_', 'BOX_'):
            table[k+'WAVE'] = waves
            table[k+'MASK'] = [True, True, False, True, True, True]
            for field in ('COUNTS_IVAR', 'FLAM', 'FLAM_SIG', 'FLAM_IVAR'):
                table[k+field] = np.ones_like(waves)
        fits.HDUList([fits.PrimaryHDU(header=self.header),
                      fits.BinTableHDU(table, name='SPAT0010')]).writeto(self.frame, overwrite=True)
        original = self.frame.read_bytes()
        dest = self.root/'new'
        args = ['--sensfile', str(self.response()), '--partial-dir', str(dest), str(self.frame)]
        runner = CliRunner()
        self.assertEqual(runner.invoke(flux.main, args+['--dry-run']).exit_code, 0)
        self.assertFalse(dest.exists())
        with patch.object(flux.subprocess, 'run', side_effect=CalledProcessError(1, 'flux')):
            self.assertNotEqual(runner.invoke(flux.main, args).exit_code, 0)
        self.assertFalse(dest.exists())

        def engine(cmd, cwd, check):
            self.assertTrue(check)
            self.assertIn('extrap_sens=False', (cwd/cmd[1]).read_text())
            with fits.open(cwd/'spectra'/self.frame.name) as staged:
                np.testing.assert_array_equal(staged[1].data['OPT_WAVE'], [0,3500,4000,5000,9000,0])

        with patch.object(flux.subprocess, 'run', side_effect=engine):
            result = runner.invoke(flux.main, args)
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertNotEqual(runner.invoke(flux.main, args).exit_code, 0)
        self.assertEqual(original, self.frame.read_bytes())
        with fits.open(dest/self.frame.name) as out:
            for k in ('OPT', 'BOX'):
                np.testing.assert_array_equal(out[1].data[k+'_WAVE'], waves)
                np.testing.assert_array_equal(out[1].data[k+'_MASK'], [0,1,0,1,1,0])
                np.testing.assert_array_equal(out[1].data[k+'_FLAM_IVAR'], [0,1,1,1,1,0])
                self.assertEqual(out[1].header[k+'NOUT'], 2)
                self.assertEqual(out[1].header[k+'WMIN'], 3500.)
                self.assertEqual(out[1].header[k+'WMAX'], 9000.)
        with self.assertRaises(click.ClickException):
            flux.select_response(self.frame, [flux.read_response(Path(args[1]))], 12)
        for response in (self.response('old.fits', hour=18), self.response('thin.fits', slit='Slit_0.8')):
            with self.assertRaises(click.ClickException):
                flux.select_response(self.frame, [flux.read_response(response)], 12, partial=True)
        with fits.open(self.frame, mode='update') as hdus:
            hdus[1].data['OPT_WAVE'][:] = 3000.
        with self.assertRaisesRegex(click.ClickException, 'overlap'):
            flux.select_response(self.frame, [flux.read_response(Path(args[1]))], 12, partial=True)

    def test_reject_bad_response_data(self):
        for i, (hdu, column, value) in enumerate([
                ('ZEROPOINT', None, np.nan), ('SENS', 'SENS_FLUXED_STD_MASK', False),
                ('SENS', 'SENS_FLUXED_STD_FLAM', 1.25)]):
            path = self.response(f'bad{i}.fits')
            with fits.open(path, mode='update') as hdus:
                if column:
                    hdus[hdu].data[column][:] = value
                else:
                    hdus[hdu].data[:] = value
            with self.assertRaises(ValueError):
                flux.read_response(path)
