import unittest
import numpy as np
from scripts.pynot_coadd import coadd, interpolate


class PyNOT(unittest.TestCase):
    def test_linear_shift_and_independent_errors(self):
        x = np.arange(5000., 5006.)
        f = 2 * (x-4999)
        epochs = {'Epoch 1': dict(WAVE=x, FLUX=f, ERR=x*0+1),
                  'Epoch 2': dict(WAVE=x+.5, FLUX=(f+1)/2, ERR=x*0+.5)}
        flux, error, scales = coadd(epochs)
        np.testing.assert_allclose(flux, f)
        np.testing.assert_allclose(error, [1.] + [1/np.sqrt(3)]*5)
        self.assertAlmostEqual(scales['Epoch 2'], 2.)
        np.testing.assert_allclose(epochs['Epoch 2']['FLUX'], (f+1)/2)

    def test_preserve_gaps_and_reject_bad_grids(self):
        x = np.array([1., 2., 3.])
        y, err = interpolate(x, x, np.array([1., 0., 1.]), np.arange(1., 4., .5))
        np.testing.assert_allclose(y, [1., np.nan, np.nan, np.nan, 3., np.nan])
        with self.assertRaises(ValueError):
            interpolate(x[::-1], x, x, x)

    def test_inverse_variance_ratios(self):
        epochs = {'Epoch 1': dict(WAVE=[5000., 6000.], FLUX=[1., 2.], ERR=[.1, .4]),
                  'Epoch 2': dict(WAVE=[5000., 6000.], FLUX=[1., 1.], ERR=[.1, .2])}
        self.assertAlmostEqual(coadd(epochs)[2]['Epoch 2'], 18/17)

    def test_pynot_mask_and_non_mutation(self):
        from astropy.table import Table
        ref = Table(dict(WAVE=[5000., 5001., 5002.], FLUX=[1., 888., 3.],
                         ERR=[1., 1., 1.], MASK=[False, True, False]))
        flux, err, scales = coadd({'Epoch 1': ref})
        np.testing.assert_allclose(flux, [1., np.nan, 3.])
        np.testing.assert_allclose(err, [1., np.nan, 1.])
        self.assertEqual(scales, {'Epoch 1': 1.})
        np.testing.assert_array_equal(ref['ERR'], 1.)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            coadd({'Epoch 1': ref, 'Epoch 2': dict(WAVE=[6000., 6001.], FLUX=[1., 2.], ERR=[1., 1.])})

    def test_notebook_startup_from_both_directories(self):
        import json
        from pathlib import Path
        import subprocess
        import sys
        root = Path(__file__).resolve().parents[1]
        cells = json.loads((root/'scripts/upload_fritz_pynot.ipynb').read_text())['cells']
        code = '\n'.join(''.join(cell['source']) for cell in cells[:2])
        code += "\nassert coadd.__module__ == 'pynot_coadd' and callable(get_groups) and callable(savefig_light)"
        for directory in [root, root/'scripts']:
            with self.subTest(directory=directory):
                subprocess.run([sys.executable, '-c', code], cwd=directory, check=True)

    def test_selected_extension_metadata_and_input_guards(self):
        from pathlib import Path
        import tempfile
        from astropy.io import fits
        from astropy.table import Table
        from scripts.pynot_coadd import read_epochs

        with tempfile.TemporaryDirectory() as folder:
            a, b = [Path(folder)/f'{x}.fits' for x in ('a', 'b')]
            primary = fits.PrimaryHDU()
            primary.header.update(TELESCOP='NOT', INSTRUME='ALFOSC', TCSTGT='other')
            spec = fits.BinTableHDU(Table(dict(WAVE=[5000., 5001.], FLUX=[1., 2.], ERR=[.1, .2])),
                                    name='OBJ2')
            spec.header.update(TCSTGT='target', ALGRNM='4', ALAPRTNM='1', EXPTIME=15.)
            hdus = fits.HDUList([primary, fits.ImageHDU(), spec])
            hdus.writeto(a)
            spec.header['EXPTIME'] = 30.
            hdus.writeto(b)
            inputs = [(a, 'OBJ2'), (b, 2)]
            epochs, headers = read_epochs(inputs)
            self.assertEqual(headers[0]['TCSTGT'], 'target')
            self.assertEqual(headers[0]['TELESCOP'], 'NOT')
            self.assertEqual(sum(h['EXPTIME'] for h in headers), 45.)
            np.testing.assert_array_equal(coadd(epochs)[0], [1., 2.])
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                read_epochs([(a, 2), (a, 'OBJ2')])
            spec.header['TCSTGT'] = 'another'
            hdus.writeto(b, overwrite=True)
            with self.assertRaisesRegex(ValueError, 'TCSTGT'):
                read_epochs(inputs)
