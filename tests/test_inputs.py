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

    def test_telluric_parent_requires_matching_flux_and_accepted_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = 'SPAT0250-SLIT0250-DET01'
            primary = fits.PrimaryHDU()
            primary.header.update(TARGET='test', MJD=60000., DISPNAME='g4', DECKER='1')
            primary.header['FILENAME'] = 'raw.fits'
            fits.HDUList([primary, fits.ImageHDU(name=trace)]).writeto(root/'spec.fits')
            for item in ['PypeIt Coadded 1 objects from 1 spec1d files', 'From "spec.fits"', trace]:
                primary.header.add_history(item)
            source = Table(dict(wave=[0., 5000.], flux=[0., 3.]))
            fits.HDUList([primary, fits.BinTableHDU(source)]).writeto(root/'coadd.fits')
            del primary.header['HISTORY']
            for f in (6., 8.):
                out = root/f'corrected-{f}.fits'
                table = Table(dict(wave=[5000.], flux=[f], mask=[1], telluric=[.5]))
                fits.HDUList([primary, fits.BinTableHDU(table)]).writeto(out)
                if f == 6.:
                    self.assertEqual(list(contributors(out, None, root, root/'coadd.fits')), ['raw.fits'])
                else:
                    with self.assertRaisesRegex(ValueError, 'does not match'):
                        contributors(out, None, root, root/'coadd.fits')
