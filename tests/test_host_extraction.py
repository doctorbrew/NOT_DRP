import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.special import beta

from scripts import host_extract as host
from scripts import photometry_qc as qc


class SpatialTest(unittest.TestCase):
    def setUp(self):
        self.x = np.tile(np.arange(-32.0, 33.0), (3, 1))
        x = self.x
        a = 4 / np.sqrt(2 ** (1 / 3) - 1)
        self.psf = (1 + (x / a) ** 2) ** -3 / (a * beta(0.5, 2.5))
        self.background = 31 + 1.2 * x + 42 * 2 ** (-((x / 16) ** 2))
        self.counts = self.psf * np.array([[1500], [0], [-45]]) + self.background

    def test_mask_and_signed_flux(self):
        w = np.ones_like(self.x)
        w[:, 28] = 0.0
        self.counts[:, 28] = 1e9
        self.counts[:, 19] = np.nan
        amp, var, chi, ok, terms = host.fit_rows(self.x, self.counts, w, 8, 3, 32)
        np.testing.assert_allclose(amp, [1500, 0, -45], atol=1e-7)
        np.testing.assert_allclose(terms[:, 0], 42)
        self.assertTrue(np.all(ok & (var > 0) & (chi < 1e-10)))

    def test_masked_core_and_degenerate_width(self):
        w = (abs(self.x) > 4).astype(float)
        self.assertFalse(host.fit_rows(self.x, self.counts, w, 8, 3, 32)[3].any())
        with self.assertRaises(ValueError):
            host.fit_rows(self.x, self.counts, w, 8, 3, 9)

    def test_variance_calibration(self):
        rng = np.random.default_rng(42)
        x = np.repeat(self.x[:1], 1500, axis=0)
        noise = rng.normal(0, 3, size=x.shape)
        amp, var, _, ok, _ = host.fit_rows(x, self.counts[:1] + noise, np.ones_like(x) / 9, 8, 3, 32)
        pull = (amp - 1500) / np.sqrt(var)
        self.assertTrue(ok.all())
        self.assertLess(abs(pull.mean()), 0.1)
        self.assertLess(abs(pull.std() - 1), 0.08)

    def test_mismatched_exposure(self):
        with TemporaryDirectory() as d:
            paths = [Path(d) / n for n in ('a.fits', 'b.fits')]
            for p in paths:
                unit = fits.PrimaryHDU()
                unit.header['FILENAME'] = p.name
                unit.writeto(p)
            with self.assertRaisesRegex(ValueError, 'FILENAME'):
                host.extract(*paths, 'SPAT0001', 6)


class EndToEndTest(unittest.TestCase):
    def test_trial_and_photometry_keep_uncalibrated_scale(self):
        # A known point source and bright host share the same trace.
        wave = np.arange(3600.0, 7660.0, 4.0)
        n = len(wave)
        x = np.tile(np.arange(-32.0, 33.0), (n, 1))
        width = 8 * (wave / 6000) ** (-0.2)
        a = width[:, None] / (2 * np.sqrt(2 ** (1 / 3) - 1))
        psf = (1 + (x / a) ** 2) ** -3 / (a * beta(0.5, 2.5))
        point = 363.1 * qc.C_A / 1e12 / wave**2
        image = psf * point[:, None] * 100 + 120 * 2 ** (-((x / 16) ** 2)) + 28
        header = fits.Header(
            dict(
                FILENAME='raw.fits',
                TARGET='example',
                MJD=60000.0,
                EXPTIME=1200.0,
                PYP_SPEC='not_alfosc',
                BINNING='1,1',
                DISPNAME='Grism_4',
            )
        )
        trace = 'SPAT0032-SLIT0032-DET01'
        table = fits.BinTableHDU.from_columns(
            [
                fits.Column(name=k, format='D', array=np.broadcast_to(v, wave.shape))
                for k, v in [
                    ('OPT_WAVE', wave),
                    ('TRACE_SPAT', 32.0),
                    ('OPT_COUNTS', point * 300),
                    ('OPT_FLAM', point * 3),
                    ('OPT_FLAM_IVAR', 1.0),
                    ('OPT_MASK', 1.0),
                ]
            ],
            name=trace,
        )
        table.header['DET'] = 'DET01'
        images = [
            fits.ImageHDU(np.broadcast_to(v, x.shape), name='DET01-' + k)
            for k, v in [
                ('SCIIMG', image),
                ('SKYMODEL', 28.0),
                ('WAVEIMG', wave[:, None]),
                ('IVARMODEL', 1.0),
                ('BPMMASK', 0),
            ]
        ]
        records = [
            dict(
                obj_id='example',
                filter='ztf' + b,
                mjd=m,
                mag=17.5,
                magerr=0.02,
                instrument_name='ZTF',
                magsys='ab',
            )
            for b in 'gr'
            for m in (59999.5, 60000.5)
        ]
        profiles = [
            (b, (np.array([lo, hi]), np.ones(2)), {})
            for b, lo, hi in [('g', 4000.0, 5500.0), ('r', 5500.0, 7300.0)]
        ]
        with TemporaryDirectory() as d:
            one, two, out = [Path(d) / name for name in ('one.fits', 'two.fits', 'trial.fits')]
            fits.HDUList([fits.PrimaryHDU(header=header), table]).writeto(one)
            fits.HDUList([fits.PrimaryHDU(header=header)] + images).writeto(two)
            host.extract(one, two, trace, 8.0, beta=3.0).writeto(out)
            report = qc.validate(out, records, profiles)
            self.assertEqual(report['status'], 'review')
            self.assertIn('probable_host_contamination', report['flags'])
            for result in report['bands'].values():
                self.assertAlmostEqual(result['ratio'], 1.0, places=5)
                self.assertAlmostEqual(result['original_ratio'], 3.0, places=5)
            self.assertEqual(qc.validate(out, [], profiles)['status'], 'incomplete')
