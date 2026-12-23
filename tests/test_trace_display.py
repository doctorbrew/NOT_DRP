"""Aperture preview checks independent of rendering and line-fitting tests."""

import unittest
import numpy as np

from scripts.host_lines.search import extract_2d_line_spectrum
from scripts.trace_review.display import aperture_preview


class PreviewTest(unittest.TestCase):
    def setUp(self):
        rows, cols = 20, 160
        self.a = dict(
            data=np.full((rows, cols), 15.0),
            wave=6000.0 + 3.5 * np.arange(rows)[:, None] + 0.01 * (np.arange(cols) - 80),
            mask=np.zeros((rows, cols), int),
            trace=np.full(rows, 80.25),
            ivar=np.full((rows, cols), 0.25),
        )
        self.a["data"][:, 71:91] += np.arange(rows)[:, None]

    def test_isolated_cr_does_not_remove_neighbour(self):
        a = self.a
        a["mask"][8, 84] = 2
        a["data"][8, 84] = 1e9
        e = extract_2d_line_spectrum(a, radius=10)
        before = e["counts"].copy()
        p = aperture_preview(a, e, 10, extract_bit=True)
        self.assertFalse(e["valid"][9])
        self.assertTrue(p["full_mask"][9])
        self.assertEqual(p["counts"][9], 180)
        self.assertFalse(p["native"][8])
        self.assertTrue(np.isnan(p["counts"][8]) and np.isnan(p["sigma"][8]))
        self.assertAlmostEqual(p["sigma"][9] ** 2, 20 * 4 + 20**2 * e["sky_variance"][9])
        np.testing.assert_array_equal(e["counts"], before)
        self.assertEqual(a["mask"][8, 84], 2)

    def test_extract_restoration_is_explicit_and_never_waives_other_bits(self):
        a = self.a
        a["mask"][4:8, 71] = [256, 258, 256, 1]
        a["mask"][6, 90] = 2
        a["mask"][8, 91] = 2  # outside this aperture
        e = extract_2d_line_spectrum(a, radius=10)
        strict = aperture_preview(a, e, 10)
        trial = aperture_preview(a, e, 10, extract_bit=True)
        self.assertTrue(np.isnan(strict["counts"][4:8]).all())
        self.assertEqual(trial["counts"][4], 80)
        self.assertTrue(np.isnan(trial["counts"][5:8]).all())
        self.assertTrue(trial["full_mask"][8])
        self.assertEqual(np.flatnonzero(trial["extract_only"]).tolist(), [4])
        np.testing.assert_array_equal(strict["native"], trial["full_mask"])
        np.testing.assert_array_equal(
            trial["native"], trial["full_mask"] | trial["extract_only"]
        )

    def test_incomplete_or_tilted_rows_are_missing(self):
        a = self.a
        e = extract_2d_line_spectrum(a, radius=10)
        a["wave"][4, 83] += 1
        a["ivar"][5, 85] = 0
        a["data"][6, 71] = np.nan
        e["sky_valid"][7] = False
        a["wave"][8, 80] = np.nan
        p = aperture_preview(a, e, 10)
        self.assertGreater(p["tilt_px"][4], 0.1)
        self.assertTrue(np.isnan(p["counts"][4:9]).all())
        self.assertFalse(aperture_preview(a, e, 82)["native"].any())
        with self.assertRaises(ValueError):
            aperture_preview(a, dict(e, trace=e["trace"] + 1), 10)
