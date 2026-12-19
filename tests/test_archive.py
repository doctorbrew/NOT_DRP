from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
from astropy.io import fits
from scripts.prepare_dataset import prepare


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.date = '2026-01-02'
        self.archive = self.root / (self.date + '.zip')
        self.image = self.root / 'A.fits'
        fits.PrimaryHDU().writeto(self.image)

    def test_cleanup_only_complete_import(self):
        for extra in (False, True):
            date = '2026-01-03' if extra else self.date
            archive = self.root / (date + '.zip')
            with ZipFile(archive, 'w') as z:
                z.write(self.image, date + '/alfosc/calib/A.fits')
                if extra:
                    z.writestr('untouched.txt', 'other')
            self.assertIn('A.fits', prepare(self.root, date, True).read_text())
            self.assertEqual(archive.exists(), extra)
            with self.assertRaises(FileExistsError):
                prepare(self.root, date, True)

    def test_collision_never_publishes_or_removes_source(self):
        with ZipFile(self.archive, 'w') as z:
            for name in ('alfosc/A.fits', 'alfosc/calib/A.fits'):
                z.write(self.image, self.date + '/' + name)
        with self.assertRaises(FileExistsError):
            prepare(self.root, self.date, True)
        self.assertTrue(self.archive.exists())
        self.assertFalse((self.root / self.date).exists())
