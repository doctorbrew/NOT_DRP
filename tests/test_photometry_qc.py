import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits

from scripts import photometry_qc as qc


class PhotometryTest(unittest.TestCase):
    def setUp(self):
        wave = np.arange(4000.0, 7001.0, 2.0)
        self.curve = (np.array([4100.0, 5000.0, 6900.0]), np.array([0.2, 1.0, 0.4]))
        self.data = dict(
            wave=wave,
            flux=363.1 * qc.C_A / 1e12 / wave**2,
            ivar=np.ones_like(wave),
            mask=np.ones_like(wave),
        )

    def test_flat_ab_and_convergence(self):
        a = qc.synthetic(self.data, self.curve)
        b = qc.synthetic(self.data, self.curve, 0.1)
        self.assertAlmostEqual(a['synthetic_ab'], 17.5, places=6)
        self.assertAlmostEqual(a['synthetic_ab'], b['synthetic_ab'], places=6)
        self.assertEqual(a['flags'], [])

    def test_no_partial_normalization(self):
        self.data['mask'][500:507] = 0
        self.data['flux'][500:507] = 99999
        a = qc.synthetic(self.data, self.curve)
        self.assertIn('masked_interval', a['flags'])
        self.assertAlmostEqual(a['synthetic_ab'], 17.5, places=5)
        self.data['ivar'][505:555] = 0
        self.assertNotIn('synthetic_ab', qc.synthetic(self.data, self.curve))
        self.data['mask'][:200] = 0
        self.assertIn('incomplete_spectrum', qc.synthetic(self.data, self.curve)['flags'])

    def test_bracketing_and_deduplication(self):
        r = dict(
            obj_id='a', instrument_name='ZTF', filter='ztfg', mag=18, magerr=0.05, magsys='ab', mjd=101
        )
        rows = [r, dict(r, origin='fp', mag=17), dict(r, obj_id='b', mjd=99), dict(r, mjd=98, mag=None)]
        p = qc.nightly(rows, 'a', 100, 'g')
        self.assertEqual(len(p), 1)
        self.assertEqual(qc.estimate(p)['flags'], ['unbracketed'])
        self.assertAlmostEqual(qc.estimate(qc.nightly(rows, 'a', 101, 'g'))['ab'], 17)
        rows.append(dict(r, mjd=96))
        self.assertIn('sparse_timing', qc.estimate(qc.nightly(rows, 'a', 100, 'g'))['flags'])
        self.assertEqual(qc.nightly(rows, 'a', 100, 'r'), [])
        self.assertEqual(qc.estimate([])['flags'], ['no_photometry'])

    def test_reasons(self):
        for d, expected in [(0, 'consistent'), (0.4, 'review')]:
            bands = {k: dict(flags=[], photometry=dict(flags=[]), delta_mag=d) for k in 'gr'}
            self.assertEqual(qc.assess(bands)['status'], expected)
        self.assertIn('check_calibration', qc.assess(bands)['flags'])
        bands['g']['delta_mag'] = -0.4
        for b in bands.values():
            b.update(original_ratio=4, removed_fraction=0.6, model_span_mag=0.35)
        flags = qc.assess(bands)['flags']
        self.assertIn('colour_mismatch', flags)
        self.assertIn('probable_host_contamination', flags)
        self.assertIn('spatial_model_sensitive', flags)
        self.assertNotIn('check_calibration', flags)

    def test_refuse_unverified_filters(self):
        with TemporaryDirectory() as d:
            (Path(d) / 'profile.xml').write_text('<empty/>')
            with self.assertRaisesRegex(ValueError, 'Missing verified'):
                list(qc.filters(d))

    def test_coadd_report(self):
        h = fits.Header(dict(PYP_SPEC='not_alfosc', TARGET='a', MJD=60000.))
        table = fits.BinTableHDU.from_columns([
            fits.Column(name=k, format='D', array=v) for k, v in self.data.items()
        ])
        table.header['FLUXED'] = True
        profiles = [(band, self.curve, {}) for band in 'gr']
        rows = [dict(obj_id='a', instrument_name='ZTF', filter='ztf'+band,
                     mjd=mjd, mag=17.5, magerr=.05, magsys='ab')
                for band in 'gr' for mjd in (59999.5, 60000.5)]
        with TemporaryDirectory() as d:
            path = Path(d)/'coadd.fits'
            fits.HDUList([fits.PrimaryHDU(header=h), table]).writeto(path)
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'midpoint'):
                qc.validate(path, rows, profiles)
            report = qc.validate(path, rows, profiles, mid=60000.01)
            self.assertEqual(report['status'], 'consistent')
            self.assertAlmostEqual(report['bands']['g']['ratio'], 1., places=5)
            self.assertEqual(qc.validate(path, [], profiles, mid=60000.01)['status'], 'incomplete')
            self.assertEqual(path.read_bytes(), before)
