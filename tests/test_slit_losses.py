"""Numerical and acquisition checks for the point-source slit-loss diagnostic."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import dblquad

from scripts import slit_losses as sl


class SlitLossTests(unittest.TestCase):
    def test_long_slit_matches_normalized_two_dimensional_integral(self):
        for width, offset, fwhm, beta in [
            (0.988, 0, 0.9, 3.5),
            (1.3, -0.65, 1.1, 2.3),
            (1, 2, 1.07, 2.92),
        ]:
            alpha2 = fwhm**2 / (4 * (2 ** (1 / beta) - 1))

            def density(x, y):
                r2 = x * x + (y - offset) ** 2
                return (beta - 1) / (np.pi * alpha2) * (1 + r2 / alpha2) ** (-beta)

            integral, _ = dblquad(density, -width / 2, width / 2, -np.inf, np.inf)
            self.assertAlmostEqual(
                sl.moffat_transmission(width, offset, fwhm, beta), integral, places=8
            )

    def test_valid_ranges_and_symmetry(self):
        t = sl.moffat_transmission([1e-6, 1, 1, 1e4], [0, -0.3, 0.3, 0], 1, 3)
        np.testing.assert_allclose(t[[0, 3]], [0, 1], atol=1e-6)
        self.assertAlmostEqual(t[1], t[2])
        for bad in [(0, 0, 1, 3), (1, np.nan, 1, 3), (1, 0, -1, 3), (1, 0, 1, 1)]:
            with self.assertRaises(ValueError):
                sl.moffat_transmission(*bad)

    def test_high_airmass_blue_loss_and_dither_sign(self):
        def model(pa, offset=0, x=2.1):
            return sl.slit_losses(
                [4000, 5500, 9000],
                width_as=0.988,
                seeing_as=1,
                beta=3,
                airmass=x,
                slit_pa_deg=pa,
                parallactic_deg=60,
                offset_as=offset,
            )

        aligned = model(60)
        np.testing.assert_allclose(aligned["dar_as"], 0)
        np.testing.assert_allclose(model(0, x=1)["dar_as"], 0)
        off = model(0)
        self.assertGreater(off["dar_as"][0], 0.9)
        self.assertLess(off["dar_as"][2], -0.5)
        self.assertEqual(off["dar_as"][1], 0)
        self.assertLess(off["transmission"][0], aligned["transmission"][0])
        self.assertAlmostEqual(off["transmission"][1], aligned["transmission"][1])
        np.testing.assert_allclose(off["loss"] + off["transmission"], 1)
        a, b = model(0, 0.12)["transmission"], model(0, -0.12)["transmission"]
        self.assertLess(a[0], b[0])
        self.assertGreater(a[2], b[2])
        np.testing.assert_allclose(a, model(180, -0.12)["transmission"])
        with self.assertRaises(ValueError):
            model(0, x=0.9)

    def test_seeing_scaling_over_time(self):
        m = sl.slit_losses(
            [4000, 5500],
            width_as=1,
            seeing_as=1.2,
            beta=3,
            airmass=np.array([[1.1], [2.2]]),
            acquisition_airmass=1.1,
            slit_pa_deg=20,
            parallactic_deg=20,
        )
        np.testing.assert_allclose(m["fwhm_as"][:, 1], [1.2, 1.2 * 2**0.6])
        self.assertGreater(m["fwhm_as"][0, 0], m["fwhm_as"][0, 1])

    def test_field_fit_excludes_target_saturation_and_unmatched_peaks(self):
        y, x = np.indices((360, 360))
        image = 300 + 0.05 * x + np.random.default_rng(42).normal(0, 3, x.shape)
        positions = [
            (70, 70),
            (70, 270),
            (240, 80),
            (245, 270),
            (180, 180),
            (180, 70),
            (290, 175),
        ]
        for i, (cx, cy) in enumerate(positions):
            amp = 60000 if i == 5 else 1600
            r2 = (x - cx - 0.2) ** 2 + (y - cy + 0.3) ** 2
            image += amp * (1 + 4 * (2 ** (1 / 3) - 1) * r2 / 25) ** -3
        fit, _ = sl.measure_seeing(image, positions[:-1], 0.214)
        self.assertEqual(len(fit["stars"]), 4)
        self.assertAlmostEqual(fit["seeing_as"], 1.07, delta=0.02)
        self.assertAlmostEqual(fit["beta"], 3, delta=0.1)
        with self.assertRaises(ValueError):
            sl.measure_seeing(image, positions[:2], 0.214)

    def test_no_assumption_of_adc_or_centring(self):
        for h in [{}, {"ADCARM": "IN"}]:
            with self.assertRaisesRegex(ValueError, "ADC"):
                sl.observing_geometry(h)
        with self.assertRaisesRegex(ValueError, "geometry"):
            sl.acquisition_psf({"open": "op.fits", "status": "REVIEW"}, None, None)

    def test_header_geometry_tracks_meridian_crossing(self):
        # Equatorial observatory, source due south at mid-exposure.
        h = {
            "ADCARM": "OUT",
            "ALAPRORI": "Horizontal",
            "EXPTIME": 600,
            "OBSGEO-X": 6378137,
            "OBSGEO-Y": 0,
            "OBSGEO-Z": 0,
            "RA": 90,
            "DEC": -30,
            "EQUINOX": 2000,
            "DATE-OBS": "2000-01-01T12:00:00",
            "ST": 6 - 24 * 300 / 86164.09,
            "AIRMASS": 1 / (np.cos(np.pi / 6) * np.cos(2 * np.pi * 300 / 86164.09)),
        }
        x, q = sl.observing_geometry(h)
        self.assertAlmostEqual(x[2], 2 / np.sqrt(3), places=6)
        self.assertAlmostEqual(q[2], 0, places=5)
        self.assertGreater(q[-1], 0)
        np.testing.assert_allclose(q, -q[::-1], atol=1e-5)
        h["AIRMASS"] = 2.1
        with self.assertRaisesRegex(ValueError, "airmass"):
            sl.observing_geometry(h)

    def test_observed_core_and_aperture_loss_independent_of_requested_position(self):
        y, x = np.indices((320, 320))
        # The brighter missed source is below the slit. The central observed
        # peak is shifted by one pixel between the acquisition frames.
        core = 2000 * np.exp(-((x - 160) ** 2 + (y - 160) ** 2) / 8)
        missed = 5000 * np.exp(-((x - 157) ** 2 + (y - 149) ** 2) / 8)
        slit = 100 + np.roll(core + missed, 1, axis=0) * (abs(y - 160) <= 2)
        visit = dict(
            scale_as_pix=0.2,
            sky_slit_fwhm_as=1,
            midrow_zero_based=160,
            fit_dx_pix=0,
            fit_dy_pix=1,
            pointing_dy_pix=1.1,
            cross_as=-2,
        )
        result = sl.observed_core(100 + core + missed, slit, visit)
        self.assertAlmostEqual(result["offset_as"], 0.2, places=3)
        self.assertEqual(result["slit_x"], 160)
        # The 2″ aperture includes essentially the entire isolated Gaussian.
        clean = sl.observed_core(100 + core, slit, visit)
        expected = 1 - core[157:162].sum() / core.sum()
        self.assertAlmostEqual(clean["aperture_loss"][2.0], expected, places=4)
        self.assertGreater(result["aperture_loss"][2.0], clean["aperture_loss"][2.0])
        with self.assertRaisesRegex(ValueError, "through-slit"):
            sl.observed_core(100 + core, slit * 0, visit)
        with self.assertRaisesRegex(ValueError, "through-slit"):
            sl.observed_core(100 + core, slit + np.roll(slit, 8, axis=1), visit)

    def test_trace_match_checks_coadd_membership_and_ambiguity(self):
        h = dict(DETWIN1="[801:1300, 1:2102]", DETXBIN=1)
        core = dict(detector_x=1050)
        traces = {"central": dict(pos=248, used=[]), "second": dict(pos=417, used=[])}
        frame = dict(visit={"scale_as_pix": 0.214}, traces=traces)
        self.assertEqual(sl.match_trace(frame, h, core), "central")
        traces["second"]["used"] = ["other.fits"]
        with self.assertRaises(ValueError):
            sl.match_trace(frame, h, core)
        traces["second"]["pos"] = 250
        with self.assertRaises(ValueError):
            sl.match_trace(frame, h, core)

    def test_average_transmission_not_average_offset(self):
        frame = dict(
            raw="science.fits",
            visit=dict(
                width_as=1, sky_slit_fwhm_as=0.988, cross_as=-2, status="OUTSIDE"
            ),
        )
        psf = (
            dict(
                slit_pa_deg=0,
                seeing_as=1,
                beta=3,
                acquisition_airmass=2,
                core={"offset_as": 0.15},
            ),
            None,
            (),
        )
        h = dict(AIRMASS=2, FIELD=180, ALAPRTNM="Slit_1.0")
        x, q = np.full(5, 2), np.linspace(-60, 60, 5)
        with patch.object(sl.fits, "getheader", return_value=h), patch.object(
            sl, "observing_geometry", return_value=(x, q)
        ):
            result, _, _ = sl.estimate(frame, psf)
            h["FIELD"] = 45
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                sl.estimate(frame, psf)
        self.assertEqual(result["status"], "OUTSIDE")
        self.assertAlmostEqual(result["dar_as"][0], 0)
        self.assertLess(
            result["transmission"][0],
            sl.moffat_transmission(0.988, 0.15, (4000 / 5500) ** -0.2, 3),
        )
        self.assertAlmostEqual(
            result["transmission"][60], sl.moffat_transmission(0.988, 0.15, 1, 3)
        )
        self.assertGreater(result["requested_loss_5500"], 0.95)
        self.assertLess(result["loss_at_A"][5500], 0.5)
        self.assertAlmostEqual(
            result["requested_transmission"][60],
            sl.moffat_transmission(0.988, -2, 1, 3),
        )
