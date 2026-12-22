"""Exercise the CLI without invoking a science engine or writing real spectra."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from astropy.table import Table
from click.testing import CliRunner


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'combine_spectra.py'
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location('combine_spectra', SCRIPT)
combine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(combine)


class CombineTests(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()

    def catalogue(self, name):
        Table({'name': ['SPAT0100-SLIT0250-DET01', 'SPAT0250-SLIT0250-DET01'],
               'slit': [250, 250], 'spat_pixpos': [100., 250.],
               'spat_fracpos': [.2, .5], 'box_width': [4., 4.],
               'opt_fwhm': [3., 3.], 's2n': [10., 20.]}).write(name, format='ascii.fixed_width')

    def test_single_exposure_uses_native_coadd_and_catalogue_name(self):
        with self.runner.isolated_filesystem():
            self.catalogue('one.txt')
            Path('combine.par').write_text('existing unrelated configuration')
            captured = {}
            def run(args, **kwargs):
                captured.update(args=args, check=kwargs['check'], config=Path(args[1]).read_text())
            with patch.object(combine, 'version', return_value='3.0.0'), patch.object(combine.subprocess, 'run', side_effect=run):
                result = self.runner.invoke(combine.main, ['-o', 'out.fits', '--objid', '1', 'one.fits'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn('one.fits | SPAT0250-SLIT0250-DET01', captured['config'])
            self.assertEqual(captured['args'][0], 'pypeit_coadd_1dspec')
            self.assertTrue(captured['check'])
            self.assertIn('--par_outfile', captured['args'])
            self.assertEqual(Path('combine.par').read_text(), 'existing unrelated configuration')
            self.assertFalse(Path(captured['args'][1]).exists())

    def test_post_coadd_fit_is_optional_and_failure_preserves_coadd(self):
        with self.runner.isolated_filesystem(), patch.object(combine, 'version', return_value='3.0.0'), \
                patch.object(combine.subprocess, 'run'), \
                patch.object(combine.telluric_correction, 'fit', side_effect=ValueError('grid missing')) as fit:
            self.catalogue('one.txt')
            args = ['-o', 'out.fits', '--objid', '0', 'one.fits']
            result = self.runner.invoke(combine.main, args)
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn('grid missing', result.output)
            fit.assert_called_once_with('out.fits')
            result = self.runner.invoke(combine.main, ['--no-telluric', *args])
            self.assertEqual(result.exit_code, 0, result.output)
            fit.assert_called_once()

    def test_named_and_numeric_selection_agree(self):
        with self.runner.isolated_filesystem():
            self.catalogue('one.txt')
            configs = []
            for selection in ['0', 'SPAT0100-SLIT0250-DET01']:
                with patch.object(combine, 'version', return_value='3.0.0'), patch.object(combine.subprocess, 'run', side_effect=lambda args, **kw: configs.append(Path(args[1]).read_text())):
                    result = self.runner.invoke(combine.main, ['-o', 'out.fits', '--objid', selection, 'one.fits'])
                self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(configs[0], configs[1])
            self.assertIn('SPAT0100-SLIT0250-DET01', configs[0])

    def test_multi_exposure_keeps_object_names(self):
        with self.runner.isolated_filesystem():
            self.catalogue('one.txt')
            self.catalogue('two.txt')
            configs = []
            with patch.object(combine.subprocess, 'run', side_effect=lambda args, **kw: configs.append(Path(args[1]).read_text())):
                result = self.runner.invoke(combine.main, ['-o', 'out.fits', '--objid', '1', 'one.fits', 'two.fits'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(configs[0].count('| SPAT0250-SLIT0250-DET01'), 2)

    def test_old_engine_rejects_single_exposure_before_execution(self):
        with patch.object(combine, 'version', return_value='1.14.0'), patch.object(combine.subprocess, 'run') as run:
            result = self.runner.invoke(combine.main, ['-o', 'out.fits', '--objid', '1', 'one.fits'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('PypeIt 3.0', result.output)
        run.assert_not_called()

    def test_empty_input_is_rejected(self):
        result = self.runner.invoke(combine.main, ['-o', 'out.fits'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('at least one', result.output)

    def test_invalid_object_ids_do_not_fall_back(self):
        with self.runner.isolated_filesystem():
            self.catalogue('one.txt')
            for selection in ['-1', '99', 'missing']:
                with self.subTest(selection=selection), patch.object(combine, 'version', return_value='3.0.0'), patch.object(combine.subprocess, 'run') as run:
                    result = self.runner.invoke(combine.main, ['-o', 'out.fits', '--objid', selection, 'one.fits'])
                    self.assertNotEqual(result.exit_code, 0)
                    run.assert_not_called()

    def test_engine_failure_is_propagated(self):
        with self.runner.isolated_filesystem():
            self.catalogue('one.txt')
            failure = subprocess.CalledProcessError(1, 'pypeit_coadd_1dspec')
            with patch.object(combine, 'version', return_value='3.0.0'), patch.object(combine.subprocess, 'run', side_effect=failure):
                result = self.runner.invoke(combine.main, ['-o', 'out.fits', '--objid', '1', 'one.fits'])
            self.assertNotEqual(result.exit_code, 0)
            self.assertIs(result.exception, failure)

    def test_no_implicit_center_or_repeated_exposure(self):
        with self.runner.isolated_filesystem():
            self.catalogue('one.txt')
            with patch.object(combine, 'version', return_value='3.0.0'), patch.object(combine.subprocess, 'run') as run:
                for args in [['one.fits'], ['--objid', '1', 'one.fits', './one.fits']]:
                    result = self.runner.invoke(combine.main, ['-o', 'out.fits'] + args)
                    self.assertNotEqual(result.exit_code, 0)
                run.assert_not_called()

    def test_existing_output_requires_overwrite(self):
        with self.runner.isolated_filesystem():
            Path('out.fits').write_bytes(b'original')
            with patch.object(combine, 'version', return_value='3.0.0'), patch.object(combine.subprocess, 'run') as run:
                result = self.runner.invoke(combine.main, ['-o', 'out.fits', '--objid', '1', 'one.fits'])
            self.assertNotEqual(result.exit_code, 0)
            self.assertEqual(Path('out.fits').read_bytes(), b'original')
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
