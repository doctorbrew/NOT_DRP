from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from click.testing import CliRunner
import numpy as np

from scripts import create_sensfunc as sens


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()
        self.day = '2025-03-23'
        self.header = fits.Header(dict(PYP_SPEC='not_alfosc', DISPNAME='Grism_4',
                                       BINNING='1,1', DECKER='Slit_1.3', MJD=60758.1))
        self.w = np.arange(4000., 9000., 5.)
        self.ones = np.ones_like(self.w)

    def source(self, name='Feige34', file='spec1d_a.fits'):
        folder = Path('sci') / f'{self.day}-STD-{name}'
        folder.mkdir(parents=True, exist_ok=True)
        tab = Table(dict(OPT_WAVE=self.w, OPT_COUNTS=100*self.ones,
                         OPT_COUNTS_IVAR=self.ones, OPT_MASK=self.ones>0,
                         OPT_COUNTS_SKY=self.ones))
        path = folder / file
        fits.HDUList([fits.PrimaryHDU(header=self.header),
                      fits.BinTableHDU(tab, name='SPAT0248')]).writeto(path)
        return path

    def engine(self, args, cwd, check):
        self.assertTrue(check)
        self.assertNotIn('--debug', args)
        self.assertTrue(Path(args[3]).exists())
        header = self.header.copy()
        header['DATE-OBS'] = Time(header['MJD'], format='mjd').isot
        tab = Table(dict(SENS_WAVE=[self.w], SENS_FLUXED_STD_WAVE=[self.w],
                         SENS_FLUXED_STD_FLAM=[self.ones], SENS_FLUXED_STD_FLAM_IVAR=[self.ones],
                         SENS_FLUXED_STD_MASK=[self.ones>0], SENS_STD_MODEL_FLAM=[self.ones]))
        out = Path(cwd)/args[-1]
        fits.HDUList([fits.PrimaryHDU(header=header), fits.BinTableHDU(tab, name='SENS'),
                      fits.ImageHDU(self.w, name='WAVE'),
                      fits.ImageHDU(self.ones*16, name='ZEROPOINT')]).writeto(out)
        return out

    def test_select_and_publish_distinct_sources(self):
        with self.runner.isolated_filesystem(), patch.object(sens.subprocess, 'run', self.engine):
            self.source()
            self.source(file='spec1d_b.fits')
            self.source('Other', 'spec1d_c.fits')
            result = self.runner.invoke(sens.main, [self.day,'--standard','Feige34'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(sorted(p.name for p in Path('sens').iterdir()),
                             ['60758.1000000-spec1d_a.fits', '60758.1000000-spec1d_b.fits'])
            self.assertNotEqual(self.runner.invoke(sens.main, [self.day]).exit_code, 0)

    def test_missing_and_failed_runs_do_not_publish(self):
        with self.runner.isolated_filesystem(), patch.object(sens.subprocess, 'run') as engine:
            self.assertNotEqual(self.runner.invoke(sens.main, [self.day]).exit_code, 0)
            engine.assert_not_called()
            self.source()
            engine.side_effect = subprocess.CalledProcessError(1,'pypeit_sensfunc')
            self.assertNotEqual(self.runner.invoke(sens.main, [self.day]).exit_code, 0)
            self.assertEqual(list(Path('sens').iterdir()), [])

    def test_overwrite_preserves_last_good_response(self):
        with self.runner.isolated_filesystem(), patch.object(sens.subprocess, 'run') as engine:
            frame = self.source()
            engine.side_effect = self.engine
            old = sens.generate(frame)
            original = old.read_bytes()
            for case in ('slit', 'grid', 'time', 'quality'):
                def broken(*args, **kwargs):
                    candidate = self.engine(*args, **kwargs)
                    with fits.open(candidate, mode='update') as hdus:
                        if case == 'slit':
                            hdus[0].header['DECKER'] = 'Slit_1.0'
                        elif case == 'grid':
                            hdus['SENS'].data['SENS_WAVE'] += 2
                        elif case == 'time':
                            hdus[0].header['DATE-OBS'] = '2025-03-11T00:00:00'
                        else:
                            hdus['ZEROPOINT'].data[:] = 0
                engine.side_effect = broken
                with self.subTest(case=case), self.assertRaises(ValueError):
                    sens.generate(frame, overwrite=True)
                self.assertEqual(old.read_bytes(), original)
                self.assertEqual(list(Path('sens').iterdir()), [old])
