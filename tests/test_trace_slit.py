"""Numerical checks for the nightly along-slit Hα review."""

import json
import unittest

import numpy as np

from scripts.trace_review import slit


def detector(*, extended=False, tilt=0.01, z=0.11, amplitude=40.0):
    center = 6564.61 * (1 + z)
    x = np.arange(81) - 40.1
    wave = center + np.arange(-80, 81)[:, None] * 3.5 + tilt * x
    fw = 5 * (center / 6000) ** (-0.2)
    point = (1 + (x * 2 * np.sqrt(2 ** (1 / 3) - 1) / fw) ** 2) ** (-3)
    shape = np.exp(-0.5 * (x / 6) ** 2) if extended else point
    line = amplitude * shape * np.exp(-0.5 * ((wave - center) / 7) ** 2)
    continuum = 30 * point * (1 + (wave - center) * 0.0005)
    frame = dict(
        wave=wave,
        data=20 + line + continuum,
        sky=np.full_like(wave, 20),
        trace=np.full(len(wave), 40.1),
        mask=np.zeros_like(wave, dtype=int),
        ivar=np.ones_like(wave),
    )
    return frame, dict(seed=z, lsf_A=17, seeing_px=5.0, extract_bit=True)


class SlitTest(unittest.TestCase):
    def measure(self, frame, record, beta=3):
        samples = {}
        result = slit.measure(frame, record, samples, beta=beta)
        json.dumps(result, allow_nan=False)
        return result, samples

    def test_point_source_fractional_overlap_and_uncertainty(self):
        frame, r = detector(tilt=0)
        q, s = self.measure(frame, r)
        self.assertEqual(q["status"], "no significant excess")
        self.assertEqual(s["slit_image"].shape, (len(s["slit_wave"]), 35))
        np.testing.assert_allclose(s["slit_slice_centers"], np.arange(-15, 16, 5) - 0.1)
        self.assertEqual(len(q["slices"]), 7)
        self.assertNotIn("trial", q)
        # Exact integrated continuum from a nonzero slope over a symmetric window.
        w = s["slit_weights"][:, 17]
        self.assertAlmostEqual(w.sum(), 17 / 3.5)
        fw = q["seeing_px"]
        p = (1 + (0.1 * 2 * np.sqrt(2 ** (1 / 3) - 1) / fw) ** 2) ** (-3)
        self.assertAlmostEqual(s["slit_continuum"][17], 30 * p * 17 / 3.5)
        v = s["slit_continuum_error"][17] ** 2
        self.assertGreater(v, 0)
        self.assertAlmostEqual(s["slit_error"][17] ** 2, w @ w + v)
        self.assertAlmostEqual(
            q["slices"][3]["core_counts"], s["slit_profile"][15:20].sum()
        )
        np.testing.assert_allclose(
            s["slit_spectra"][3], s["slit_image"][:, 15:20].mean(axis=1)
        )

    def test_extension_and_asymmetry(self):
        frame, r = detector(extended=True)
        q, s = self.measure(frame, r)
        self.assertEqual(q["status"], "review extension")
        self.assertEqual([row["side"] for row in q["flanks"]], [-1, 1])
        for row in q["flanks"]:
            self.assertGreater(row["psf_excess_snr"], 3)
            self.assertGreater(row["continuum_excess_snr"], 3)
        # Only the negative side has extra line emission.
        point, _ = detector()
        frame["data"][:, 41:] = point["data"][:, 41:]
        q, s = self.measure(frame, r)
        self.assertIn("Negative flank", q["reason"])
        self.assertGreater(q["slices"][2]["snr"], q["slices"][4]["snr"])

    def test_masks_and_labelled_sensitivity(self):
        frame, r = detector(extended=True, tilt=0)
        frame["mask"][80, 40] = 256
        frame["mask"][80, 45] = 258
        frame["mask"][80, 30] = 2
        q, s = self.measure(frame, r)
        self.assertEqual(q["status"], "inconclusive")
        self.assertIsNone(q["slices"][3]["snr"])
        self.assertTrue(q["trial"]["diagnostic_only"])
        self.assertIsNotNone(q["trial"]["slices"][3]["snr"])
        for i in [1, 4]:
            self.assertIsNone(q["trial"]["slices"][i]["snr"])
        center = np.argmin(abs(s["slit_wave"] - q["center_A"]))
        self.assertTrue(np.isnan(s["slit_spectra"][3, center]))
        self.assertTrue(np.isnan(s["slit_sigma"][3, center]))
        self.assertTrue(np.isfinite(s["slit_trial_spectra"][3, center]))
        self.assertTrue(np.isnan(s["slit_trial_spectra"][4, center]))
        self.assertTrue(np.isfinite(s["slit_spectra"][3, center + 1]))
        r["extract_bit"] = False
        q, s = self.measure(frame, r)
        self.assertNotIn("trial", q)

    def test_missing_columns_are_paired(self):
        frame, r = detector()
        frame["mask"][80, 45] = 2
        q, s = self.measure(frame, r)
        self.assertEqual([row["columns"] for row in q["flanks"]], [6, 6])
        frame["mask"][80, 46:48] = 2
        q, s = self.measure(frame, r)
        self.assertEqual(q["reason"], "Incomplete matched flanks")
        self.assertFalse(q["flanks"])

    def test_absent_continuum_or_seeing_or_signal(self):
        frame, r = detector()
        q, s = self.measure(frame, r, beta=None)
        self.assertTrue(np.isnan(s["slit_psf"]).all())
        self.assertEqual(q["status"], "inconclusive")
        self.assertIsNone(q["flanks"][0]["psf_excess_snr"])
        frame["ivar"][:60] = 0
        q, s = self.measure(frame, r)
        self.assertTrue(np.isnan(s["slit_profile"]).all())
        self.assertEqual(q["status"], "inconclusive")
        q, s = self.measure(*detector(amplitude=0))
        self.assertEqual(q["reason"], "Weak line core")

    def test_telluric_core_trace_drift_and_missing_seed(self):
        frame, r = detector(z=6900 / 6564.61 - 1)
        q, s = self.measure(frame, r)
        self.assertTrue(np.isnan(s["slit_profile"]).all())
        frame, r = detector()
        frame["trace"] += np.linspace(-1, 1, len(frame["wave"]))
        q, s = self.measure(frame, r)
        self.assertEqual(q["status"], "inconclusive")
        self.assertIn("drifts", q["reason"])
        for z in [None, 1]:
            q, s = self.measure(frame, dict(r, seed=z))
            self.assertEqual(q["status"], "unavailable")
            self.assertFalse(s)
