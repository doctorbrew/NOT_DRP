"""Regression tests for the spatial Hα and flash-feature review."""

import unittest
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from scipy.integrate import quad
from scipy.special import ndtr

from scripts.trace_review import emission, halpha, pixel_edges


def field(wing_counts=0, extended=False):
    w = np.arange(4420.0, 6900.0, 3.5)
    x = np.arange(-14, 15)
    edges = pixel_edges(w)
    psf = np.exp(-0.5 * (x / 1.8) ** 2)
    psf /= psf.sum()
    lines = [
        halpha.gaussian(edges, c, 16 / 2.355 * c / halpha.REST[1]) for c in halpha.REST
    ]
    # An asymmetric, linear nebular gradient cancels in the contrast.
    nebula = 120 * lines[1] + 60 * (lines[0] / 3 + lines[2])
    compact = 1500 * lines[1] + 850 * halpha.gaussian(edges, 4687, 7)
    wings = wing_counts * halpha.exponential(edges, halpha.REST[1], 45, 16 / 2.355)
    y = (nebula[:, None] + 20) * (1 + x / 30) + (100 + compact[:, None]) * psf
    y += wings[:, None] * (1 / 7 if extended else psf)
    return dict(
        wave_vacuum=w,
        trace=np.full(len(w), 14.0),
        rectified_sky_subtracted=y,
        rectified_variance=np.ones_like(y),
        sky_valid=np.ones(len(w), bool),
        sky_variance=np.full(len(w), 5.0),
    )


def measure(e, **kwargs):
    r = dict(
        seed=0.0,
        basis="Provisional system",
        placement="",
        local_arc_samples=10,
        lsf_A=16.0,
    )
    r.update(kwargs)
    return emission.measure(e, r, {}, draws=20)


class EmissionTest(unittest.TestCase):
    def test_instrumental_convolution(self):
        edges = np.linspace(-1000, 1000, 501)
        p = halpha.exponential(edges, 0, 30, 7)
        self.assertAlmostEqual(p.sum(), 1)
        np.testing.assert_allclose(p, p[::-1], atol=1e-14)
        expected = quad(
            lambda x: np.exp(-abs(x) / 30) / 60 * (ndtr((4 - x) / 7) - ndtr(-x / 7)),
            -300,
            300,
        )[0]
        self.assertAlmostEqual(p[250], expected, places=9)

    def test_cancellation_and_mask(self):
        e = field()
        e["rectified_sky_subtracted"][0, 20] = np.nan
        a = emission.apertures(e)
        self.assertTrue(np.isnan(a["contrast"][0][0]))
        self.assertTrue(np.isfinite(a["trace"][0][0]))
        self.assertAlmostEqual(a["contrast"][1][1] ** 2, 10.5)
        self.assertAlmostEqual(a["trace"][1][1] ** 2, 7 + 49 * 5)
        e["trace"][:] = 5
        self.assertTrue(np.isnan(emission.apertures(e)["contrast"][0]).all())

    def test_compact_wings_and_extended_nitrogen(self):
        u = measure(field(4500))
        self.assertTrue(u["candidate"], u["summary"])
        self.assertEqual(u["origin"], "unconfirmed")
        self.assertGreater(u["fits"]["plus"]["nii_delta"], 20)
        a = u["fits"]["contrast"]
        self.assertLess(a["nii_delta"], 1e-5)
        self.assertEqual(a["best"], "exponential")
        self.assertGreater(a["delta"], a["null99"])
        self.assertGreater(u["features"]["He II 4686"]["contrast"]["snr"], 5)
        self.assertIsNone(a["tests"]["exponential"]["accepted_broad"])
        page = Environment(
            loader=FileSystemLoader(Path(__file__).parents[1] / "scripts"),
            undefined=StrictUndefined,
        ).get_template("nightly_emission.html")
        html = page.render(
            tr=dict(emission=u, basis="Provisional system", seed=0.0, lsf_A=16.0),
            folder=Path("."),
            f=dict(raw=Path("example.fits")),
            plot=lambda *a: "FIGURE",
        )
        self.assertIn("FIGURE", html)
        self.assertIn("Central Hα wings and He II window excess", html)

    def test_extended_wings_are_not_compact(self):
        u = measure(field(4500, extended=True))
        self.assertFalse(u["candidate"])
        self.assertLess(u["fits"]["contrast"]["delta"], 1e-5)

    def test_missing_red_wing_and_feature_support(self):
        e = field(4500)
        w = e["wave_vacuum"]
        e["sky_valid"][(w > 6610) & (w < 6660)] = False
        e["sky_valid"][(w > 4550) & (w < 4610)] = False
        u = measure(e)
        self.assertFalse(u["candidate"])
        self.assertEqual(u["fits"]["contrast"]["reason"], "Incomplete wings")
        self.assertNotIn("snr", u["features"]["He II 4686"]["contrast"])

    def test_unverified_placement(self):
        u = measure(field(4500), placement="OUTSIDE")
        self.assertFalse(u["candidate"])
        self.assertEqual(u["summary"], "Placement or line identity uncertain")
