from pathlib import Path
import tempfile
import unittest
from astropy.io import fits
import numpy as np
from scripts.trim_image import crop


class CropTests(unittest.TestCase):
    def test_move_sections_and_keep_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/'raw.fits', Path(tmp)/'crop.fits'
            hdu = fits.ImageHDU(np.arange(60).reshape(6, 10))
            hdu.header.update(CRPIX1=5., CRPIX2=3., BIASSEC='[1:2,1:6]', DATASEC='[3:10,1:6]')
            primary = fits.PrimaryHDU()
            primary.header['DETWIN1'] = '[801:810,1:6]'
            fits.HDUList([primary, hdu]).writeto(src)
            original = src.read_bytes()
            crop(src, dst, (2, 8, 1, 5))
            self.assertEqual(fits.getheader(dst)['DETWIN1'], '[803:808,2:5]')
            hdr = fits.getheader(dst, 1)
            self.assertNotIn('BIASSEC', hdr)
            self.assertEqual((hdr['CRPIX1'], hdr['CRPIX2'], hdr['DATASEC']), (3, 2, '[1:6,1:4]'))
            with self.assertRaises(OSError):
                crop(src, dst, (2, 8, 1, 5))
            with self.assertRaises(ValueError):
                crop(src, dst, (2, 80, 1, 5))
            self.assertEqual(src.read_bytes(), original)
