import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from click.testing import CliRunner

from scripts import coadd_qc as qc


class CoaddChecks(unittest.TestCase):
    def test_compare_pixel_identity(self):
        a = np.array([True, False])
        b = ~a
        self.assertEqual(qc.mask_state([a, b]), ('limit', None))
        self.assertEqual(qc.mask_state([a, b, a]), ('cycle', 2))
        self.assertEqual(qc.mask_state([a, b, b]), ('stable', 1))
        self.assertEqual(qc.mask_state([a, b, a & b, a | b, a]), ('cycle', 4))

    def test_report_only_and_no_overwrite(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            Path('in.fits').write_text('input')
            args = ['--input', 'in.fits', 'SPAT1', '--report']
            with patch.object(qc, 'load', return_value=(None, None)) as load:
                self.assertNotEqual(runner.invoke(qc.main, args+['in.fits']).exit_code, 0)
                self.assertEqual(Path('in.fits').read_text(), 'input')
                load.assert_not_called()
                result = runner.invoke(qc.main, args+['out.json'])
                self.assertEqual(result.exit_code, 0, result.output)
                report = json.loads(Path('out.json').read_text())
                self.assertEqual(report['stock'], {'state': 'single', 'passes': 0})
                self.assertEqual(report['inputs'], [['in.fits', 'SPAT1']])
                self.assertNotEqual(runner.invoke(qc.main, args+['out.json']).exit_code, 0)
                load.assert_called_once()

    def test_multi_input_reports_the_stock_cycle_without_writing_a_coadd(self):
        obj = Mock()
        result = dict(state='cycle', period=2, passes=3,
                      changing=[dict(exposure=2, index=5, wave_A=6510.)])
        with patch.object(qc, 'load', return_value=(obj, ('inputs',))), \
                patch.object(qc, 'prepare', return_value='prepared') as prep, \
                patch.object(qc, 'replay', return_value=result) as replay:
            self.assertEqual(qc.audit([('a.fits', 'A'), ('b.fits', 'B')]), result)
            prep.assert_called_once_with('inputs', obj.par)
            replay.assert_called_once_with('prepared', obj.par)
            obj.save.assert_not_called()

    def test_missing_trace_or_file(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            result = runner.invoke(qc.main, ['--input', 'absent.fits', 'SPAT1', '--report', 'out.json'])
            self.assertNotEqual(result.exit_code, 0)
            self.assertFalse(Path('out.json').exists())

    def test_experimental_replay_requires_opt_in(self):
        obj = Mock()
        trial = dict(state='stable')
        stock = dict(state='cycle')
        inputs = [('a.fits', 'A'), ('b.fits', 'B')]
        with patch.object(qc, 'load', return_value=(obj, ('inputs',))), \
                patch.object(qc, 'prepare', return_value='prepared'), \
                patch.object(qc, 'replay', return_value=stock), \
                patch.object(qc, 'reject', return_value=(None, trial)) as reject:
            self.assertEqual(qc.audit(inputs), stock)
            reject.assert_not_called()
            self.assertEqual(qc.audit(inputs, experimental=True), dict(stock=stock, experimental=trial))
            reject.assert_called_once_with('prepared', obj.par, corrected=True, spike_guard=False)
            obj.save.assert_not_called()
            reject.return_value = (None, dict(state='limit'))
            with self.assertRaisesRegex(ValueError, 'converge'):
                qc.audit(inputs, output='trial.fits')
            obj.save.assert_not_called()

    def test_trial_is_marked_before_publication_and_blocked_from_export(self):
        from astropy.io import fits
        from scripts.spectrum_inputs import read_spectrum
        from scripts.photometry_qc import validate
        obj = Mock()
        obj.save.side_effect = lambda path, overwrite: fits.PrimaryHDU().writeto(path, overwrite=overwrite)
        with CliRunner().isolated_filesystem():
            output = Path('trial.fits')
            qc.save_trial(obj, output, spike_guard=True)
            self.assertTrue(fits.getval(output, 'QAONLY'))
            self.assertTrue(fits.getval(output, 'SPKGRD'))
            with self.assertRaisesRegex(ValueError, 'Diagnostic'):
                read_spectrum(output, None)
            with self.assertRaisesRegex(ValueError, 'POINT'):
                validate(output, [], [])
            with self.assertRaises(FileExistsError):
                qc.save_trial(obj, output, single=True)
            self.assertTrue(fits.getval(output, 'SPKGRD'))

    def test_guard_needs_peer_and_local_confirmation(self):
        edges = np.arange(4000., 4012.)
        wave = np.tile(edges[:-1, None]+.25, (1, 2))
        flux = np.full_like(wave, 100.)
        ivar = np.ones_like(wave)
        valid = ivar > 0
        def spikes():
            return qc.isolated_spikes(edges, wave, flux, ivar, valid)
        flux[5, 0] += 20
        self.assertEqual(np.argwhere(spikes()).tolist(), [[5, 0]])
        self.assertTrue(valid.all())
        flux[5, 1] += 20
        self.assertFalse(spikes().any())
        flux[5, 1] -= 20
        valid[5, 1] = False
        self.assertFalse(spikes().any())
        valid[5, 1] = True
        wave[5, 1] += .6
        self.assertFalse(spikes().any())
        wave[5, 1] -= .6
        flux[4, 0] += 19
        self.assertFalse(spikes().any())

    def test_no_overwrites_or_single_guard(self):
        runner = CliRunner()
        with runner.isolated_filesystem():
            Path('in.fits').write_text('input')
            args = ['--input', 'in.fits', 'SPAT1', '--report', 'out.json']
            result = runner.invoke(qc.main, args+['--experimental-output', 'in.fits'])
            self.assertNotEqual(result.exit_code, 0)
            self.assertEqual(Path('in.fits').read_text(), 'input')
            result = runner.invoke(qc.main, args+['--spike-guard'])
            self.assertIn('two exposures', result.output)
            self.assertFalse(Path('out.json').exists())
