from pathlib import Path
import tempfile
import unittest
from astropy.table import Table
from astropy.io import fits
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from spectrum_inputs import coadd_inputs, read_spectrum, contributors


class Inputs(unittest.TestCase):
    def test_select_actual_extension_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frame.fits'
            primary = fits.PrimaryHDU()
            primary.header['FILENAME'] = 'second.fits'
            fits.HDUList([primary, fits.BinTableHDU(Table({'x': [1]}), name='FIRST'),
                          fits.BinTableHDU(Table({'x': [2]}), name='SECOND')]).writeto(path)
            with self.assertRaises(FileNotFoundError):
                read_spectrum(path, '1')
            Table({'name': ['FIRST', 'SECOND']}).write(path.with_suffix('.txt'), format='ascii.fixed_width')
            for invalid in [None, '-1', 'missing', '2']:
                with self.assertRaises(ValueError):
                    read_spectrum(path, invalid)
            for value in ['1', 'SECOND']:
                data, name = read_spectrum(path, value)
                self.assertEqual(data['x'][0], 2)
                self.assertEqual(list(contributors(path, name, tmp)), ['second.fits'])

    def test_rejected_exposure_and_split_history(self):
        trace = 'SPAT0250-SLIT0250-DET01'
        history = ['PypeIt Coadded 1 objects from 1 spec1d files', 'From "spec', '1d.fits"', trace,
                   'PypeIt DID NOT COADD 1 objects from 1 spec1d files', 'From "bad.fits"', trace]
        self.assertEqual(coadd_inputs(history), [('spec1d.fits', trace)])
        for bad in [[], history[:3], [history[0].replace('1 objects', '2 objects')] + history[1:]]:
            with self.assertRaises(ValueError):
                coadd_inputs(bad)
