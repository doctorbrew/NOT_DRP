import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.table import Table
from click.testing import CliRunner

from scripts import reduce_checked as reduction
from scripts.reduce_checked import check_trace, check_dataset
from scripts.create_sensfunc import generate


CONFIG = """[rdx]
spectrograph = not_alfosc
scidir = sci/target
setup read
 Setup B:
   name: Grism_4
setup end
data read
| a.fits | science |
| b.fits | science |
data end
"""


def trace():
    wave = np.arange(4000., 9000., 4.)
    counts = np.full_like(wave, 100.)
    table = Table(dict(OPT_WAVE=wave, OPT_COUNTS=counts, OPT_COUNTS_IVAR=counts,
                       OPT_MASK=counts > 0, OPT_COUNTS_SKY=counts * .01))
    hdu = fits.BinTableHDU(table, name='SPAT0249-SLIT0250-DET01')
    hdu.header['SPAT_PIXPOS'] = 249.
    return hdu


class CheckedReduction(unittest.TestCase):
    def test_positive_median_can_hide_failed_sky_subtraction(self):
        hdu = trace()
        hdu.data['OPT_COUNTS'][::3] = -100.
        with self.assertRaisesRegex(ValueError, 'sky subtraction'):
            check_trace(hdu)
        hdu = trace()
        hdu.data['OPT_COUNTS'][::3] = -.1
        self.assertGreater(check_trace(hdu), 0)

    def test_bad_trace(self):
        self.assertGreater(check_trace(trace(), standard=True), 10)
        for key, bad in [('OPT_COUNTS', -1.), ('OPT_COUNTS_IVAR', 0.),
                         ('OPT_COUNTS_SKY', 40.), ('OPT_MASK', False), ('OPT_WAVE', np.nan)]:
            hdu = trace()
            hdu.data[key][:] = bad
            with self.assertRaises(ValueError):
                check_trace(hdu, standard=True)

    def test_zero_exit_with_missing_output_and_stale_products(self):
        runner = CliRunner()
        with runner.isolated_filesystem(), patch.object(reduction.subprocess, 'run') as engine:
            Path('d.pypeit').write_text(CONFIG)
            result = runner.invoke(reduction.main, ['d.pypeit', '--spat', '249'])
            self.assertIn('Missing spec1d', result.output)
            self.assertIn('bspline_spacing = 0.6', Path('d.sky.pypeit').read_text())
            self.assertNotEqual(result.exit_code, 0)
            Path('sci/target').mkdir(parents=True)
            for raw in ('a', 'b'):
                header = fits.Header({'FILENAME': raw + '.fits'})
                fits.HDUList([fits.PrimaryHDU(header=header), trace()]).writeto(
                    f'sci/target/spec1d_{raw}.fits')
            self.assertEqual(len(check_dataset('d.pypeit', 250, 3)), 2)
            with self.assertRaises(ValueError):
                check_dataset('d.pypeit', 100, 3)
            result = runner.invoke(reduction.main, ['d.pypeit', '--spat', '249'])
            self.assertIn('fresh science', result.output)
            engine.assert_called_once()

    def test_extraction_grid_is_explicit(self):
        for spacing in (.6, .8, 1.):
            for radius in (1.5, 2.5):
                text = reduction.sky_config(CONFIG, '5:42,58:95', spacing, radius)
                self.assertIn(f'bspline_spacing = {spacing}', text)
                self.assertIn(f'[[extraction]]\n        boxcar_radius = {radius}', text)
        self.assertNotIn('boxcar_radius', reduction.sky_config(CONFIG))
        with self.assertRaises(ValueError):
            reduction.sky_config(CONFIG, boxcar_radius=-1)

    def test_recovery_is_explicit(self):
        preset = reduction.sky_config(CONFIG)
        self.assertIn('bspline_spacing = 1.0', preset)
        self.assertNotIn('user_regions', preset)
        self.assertIn('user_regions = 5:42,58:95', reduction.sky_config(CONFIG, '5:42,58:95'))
        for regions in ['5:42,40:90', '80:120', 'abc', '50:10', '0:3\n[rdx]']:
            with self.assertRaises(ValueError):
                reduction.sky_config(CONFIG, regions)
        with self.assertRaises(ValueError):
            reduction.sky_config(preset)

    def test_standard_preset_and_explicit_recovery(self):
        with CliRunner().isolated_filesystem(), patch.object(reduction.subprocess, 'run'):
            for name in ['day-STD-Feige34', 'day-science']:
                path = Path(name + '.pypeit')
                path.write_text(CONFIG)
                spacing = None if 'STD' in name else 1.0
                reduction.run_dataset(path, spacing=spacing)
                self.assertIn('bspline_spacing = 1.0', path.with_suffix('.sky.pypeit').read_text())
                self.assertEqual(path.read_text(), CONFIG)

    def test_failed_generation_preserves_previous_response(self):
        with CliRunner().isolated_filesystem(), patch('scripts.create_sensfunc.subprocess.run'):
            Path('sens').mkdir()
            header = fits.Header({'MJD': 60000.})
            fits.PrimaryHDU(header=header).writeto('standard.fits')
            old = Path('sens/60000.0000000-standard.fits')
            old.write_bytes(b'old response')
            with self.assertRaises(FileNotFoundError):
                generate(Path('standard.fits'), True)
            self.assertEqual(old.read_bytes(), b'old response')
