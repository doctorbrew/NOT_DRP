"""Numerical and provenance checks for ALFOSC-only trace diagnostics."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from scripts import host_extract, trace_trials
from scripts.trace_review import (
    background,
    companion,
    comparison,
    geometry,
    halpha,
    pixel_edges,
    review,
)
from scripts.trace_review.analysis import captured, digest


def blend(w, z, lsf=16, broad=0):
    edges = pixel_edges(w)
    mu = halpha.REST * (1 + z)
    lines = [halpha.gaussian(edges, c, lsf / 2.355 * c / mu[1]) for c in mu]
    return (
        50
        + 0.02 * (w - mu[1])
        + 1000 * lines[1]
        + 450 * (lines[0] / 3 + lines[2])
        + broad * halpha.gaussian(edges, mu[1], np.hypot(40 * (1 + z), lsf / 2.355))
    )


def two_traces():
    w = np.arange(6850.0, 7640.0, 3.5)
    x = np.arange(200)
    sky = np.broadcast_to(200 + 0.1 * x, (len(w), len(x)))
    f = sky.copy()
    for pos, fw in [(95, 25), (109, 16)]:
        f[:, pos : pos + 8] += blend(w, 0.11, fw)[:, None] / 8
    return dict(
        wave_vacuum=w,
        trace=np.full(len(w), 98.5),
        spatial_pixel=x,
        sky=np.zeros(len(w)),
        rectified_sky_subtracted=f,
        rectified_variance=np.full_like(f, 0.04),
        sky_valid=np.ones(len(w), bool),
        sky_variance=np.zeros(len(w)),
    )


class BroadTest(unittest.TestCase):
    def test_injected_broad_and_narrow_only_same_pixels(self):
        w = np.arange(6900.0, 7650.0, 3.5)
        for amp in (0, 1600):
            y = blend(w, 0.11, broad=amp)
            y[50] = np.nan
            r, s = halpha.compare(w, y, np.ones_like(w), 0.11, 16.0, draws=25)
            self.assertAlmostEqual(
                r["combined"]["counts_Ha_NII6585_broad"][2], amp, places=5
            )
            self.assertAlmostEqual(
                r["combined"]["counts_Ha_NII6585_broad"][0], 1000, places=5
            )
            self.assertEqual(len(s["null_delta"]), 25)
            self.assertEqual(
                r["status"],
                "review broad excess" if amp else "no significant improvement",
            )
            self.assertIsNone(r["accepted_broad"])
            self.assertIsNone(r["combined"].get("intrinsic_fwhm_kms"))
            np.testing.assert_array_equal(
                np.isfinite(s["narrow"]), np.isfinite(s["combined"])
            )
            self.assertFalse(s["used"][50])

    def test_oxygen_band_and_missing_core(self):
        w = np.arange(6550.0, 7450.0, 3.5)
        y = blend(w, 0.06370, broad=1300)
        r, s = halpha.compare(w, y, np.ones_like(w), 0.06370, 16.0, draws=12)
        self.assertEqual(r["reason"], "Incomplete wing coverage")
        self.assertEqual(r["status"], "inconclusive")
        self.assertFalse(s["used"][(w > 6850) & (w < 6960)].any())
        y[abs(w - 6564.61 * 1.06370) < 15] = np.nan
        r, s = halpha.compare(w, y, np.ones_like(w), 0.06370, 16.0)
        self.assertNotIn("combined", s)
        self.assertNotIn("delta_chi2", r)

    def test_profile_covariance_and_polynomial_background(self):
        x = np.tile(np.arange(-32.0, 33.0), (3, 1))
        for degree in (0, 1, 2):
            fit = host_extract.fit_rows(
                x,
                3 + x**degree,
                np.ones_like(x),
                6,
                3,
                32,
                degree=degree,
                covariance=True,
            )
            self.assertTrue(fit[3].all())
            np.testing.assert_allclose(fit[0], 0, atol=1e-6)
            self.assertTrue(np.all(fit[-1][:, 0, 1] < 0))


class SpatialTest(unittest.TestCase):
    def test_pair_and_correlated_trials(self):
        e = two_traces()
        row = dict(
            group="Halpha_NII",
            peak_spatial_pixel=112,
            snr=8,
            line_profile=np.zeros(200),
        )
        c = dict(spatial=dict(groups=[row]), z_halpha_hypothesis=0.11)
        g = comparison.choose_geometry(e, c)
        self.assertEqual(g["trace_detector"], 98.5)
        r, s, cross, _, _ = comparison.compare_selected(e, g, 0.11, 16.0, trials=15)
        self.assertGreater(r["width_difference_kms"], 300)
        self.assertTrue(np.all(cross > 0))
        self.assertEqual(len(r["aperture_sensitivity"]), 2)
        self.assertEqual(r["correlated_noise_trials"], 15)
        self.assertIsNone(r["fits"][0]["intrinsic_fwhm_kms"])
        with self.assertRaisesRegex(ValueError, "Another trace"):
            comparison.choose_geometry(e, c, neighbours=[(np.array([60.0]), 5)])
        row["peak_spatial_pixel"] = 99
        with self.assertRaisesRegex(ValueError, "No distinct"):
            comparison.choose_geometry(e, c)

    def test_paired_masks_apply_before_noise_trials(self):
        e = two_traces()
        e["rectified_variance"][120, 96] = np.nan
        e["rectified_variance"][130, 110] = np.nan
        specs, _, _ = comparison._extract(
            e, [[95, 103], [109, 117]], [[30, 60], [150, 180]]
        )
        for spec in specs:
            self.assertFalse(spec["valid"][120])
            self.assertFalse(spec["valid"][130])
        result, _, _, _, curves = comparison.compare_selected(
            e,
            dict(
                apertures_detector_half_open=[[95, 103], [109, 117]],
                sky_bands_detector_half_open=[[30, 60], [150, 180]],
            ),
            0.11,
            16.0,
            trials=12,
        )
        np.testing.assert_array_equal(curves[0]["wave"], curves[1]["wave"])
        self.assertEqual(result["correlated_noise_trials"], 12)

    def test_shared_holdouts_missing_flank(self):
        e = two_traces()
        e["rectified_variance"][0, :90] = np.nan
        summary, s = background.alternatives(e, [])
        self.assertEqual(len(summary), 6)
        counts, sigma = trace_trials.sky_spectrum(e, summary[1], s["holdout"])
        self.assertTrue(np.isnan(counts[0]) and np.isnan(sigma[0]))
        expected = blend(e["wave_vacuum"], 0.11, 25)
        np.testing.assert_allclose(counts[1:], expected[1:], atol=1e-6)
        self.assertTrue(np.all(sigma[1:] > np.sqrt(20 * 0.04)))
        self.assertFalse(s["common"][0].any())
        self.assertEqual(len({t["held_out"] for t in summary}), 1)
        self.assertLess(summary[1]["median_absolute_pull"], 1e-6)
        with self.assertRaises(ValueError):
            background.alternatives(e, [(np.full(200, 40), 25)])

    def test_nearby_common_mask_and_ew(self):
        e = two_traces()
        args = [
            e[k]
            for k in (
                "wave_vacuum",
                "rectified_sky_subtracted",
                "rectified_variance",
                "trace",
            )
        ]
        result, _ = background.nearby(*args, 14, 8, 0.11)
        self.assertEqual(len(result["observed_ew_A"]), 2)
        self.assertGreater(result["observed_ew_A"][0][0], 0)
        args[1][np.argmin(abs(args[0] - 6564.61 * 1.11)), 111] = np.nan
        self.assertIsNone(background.nearby(*args, 14, 8, 0.11)[0]["observed_ew_A"])
        with self.assertRaises(ValueError):
            background.nearby(*args, 5, 8, 0.11)

    def test_trace_contrast_and_growth(self):
        x = np.arange(180)
        a = np.tile(35 * np.exp(-0.5 * ((x - 91) / 3) ** 2), (160, 1))
        trace = np.full(len(a), 91.0)
        ivar = np.ones_like(a)
        r = geometry.trace_evidence(a, ivar, trace, 7)
        self.assertEqual(r["positive_bins"], 6)
        self.assertFalse(r["identity_confirmed"])
        with self.assertRaises(ValueError):
            geometry.measured_aperture(
                a, ivar, trace, 7, neighbours=[(trace + 12, 7, 6)]
            )
        self.assertGreater(geometry.measured_aperture(a, ivar, trace, 7)[0], 8)
        self.assertFalse(
            geometry.trace_evidence(
                a, ivar, trace, 7, support=np.tile(x > 90, (160, 1))
            )["accepted"]
        )

    def test_weak_inventory_budget(self):
        e = two_traces()
        r = review.review_lines(e, 16.0)
        self.assertLessEqual(len(r["features"]), 12)
        self.assertLessEqual(len(r["hypotheses"]), 3)
        self.assertIsNone(r["accepted_redshift"])
        self.assertTrue(r["features"])
        self.assertEqual(len(r["features"][0]["apertures"]), 3)


class EvidenceTest(unittest.TestCase):
    def test_flux_conservation_and_no_gap_bridging(self):
        w = np.arange(8.0)
        f = w**2
        ok = np.ones(len(w), bool)
        grid = np.arange(0.5, 8, 2)
        out, var = companion.rebin(w, f, np.ones_like(w), ok, grid)
        self.assertEqual(out.sum() * 2, f.sum())
        np.testing.assert_allclose(var, 0.5)
        ok[3] = False
        out, var = companion.rebin(w, f, np.ones_like(w), ok, grid)
        self.assertTrue(np.isnan(out[1]) and np.isnan(var[1]))
        with self.assertRaises(ValueError):
            pixel_edges(w[::-1])

    def test_capture_recovery_and_parent_hash(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "reduction-evidence"
            d.mkdir()
            image = np.zeros((80, 100))
            image[:, 50] = 100
            file = d / "test.npz"
            np.savez(
                file,
                image=image,
                good=image >= 0,
                cosmic=image < 0,
                sky_input=image == 0,
                ivar=np.ones_like(image),
            )
            entry = dict(
                raw="A.fits", file=file.name, sha256=digest(file), raw_sha256="raw"
            )
            parent = d / "capture.json"
            parent.write_text(
                json.dumps(
                    dict(
                        status="failed",
                        passes=[entry],
                        products={"spec2d.fits": "image"},
                    )
                )
            )
            r, s = trace_trials.recover(parent, "A.fits", [50], 8)
            self.assertEqual(r["status"], "failed")
            np.testing.assert_allclose(s["counts0"], 100)
            frame = dict(image=d.parent / "spec2d.fits", raw=Path("A.fits"))
            inputs = dict(raw="raw", image="image")
            self.assertFalse(captured(frame, inputs, slice(10))["cosmic_0"].any())
            file.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                captured(frame, inputs, slice(10))
            with self.assertRaises(ValueError):
                trace_trials.recover(parent, "A.fits", [50], 8)
