"""Numerical, provenance and offline regression checks for the nightly review."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from astropy.io import fits
from astropy.table import Table
import numpy as np

from scripts import acquisition_catalogs as catalogs
from scripts import nightly_review as review
from scripts import nightly_wavelength as wave
from scripts.nightly_qc import Profile


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_sky_measurement_and_weak_or_incomplete_line(self):
        x = np.arange(-27, 28, 3.0)
        y = wave.gaussian(x, 100.0, 0.2, 200.0, 2.0, 6.0)
        result = wave.measure_line(x, y, np.full_like(x, 4))
        self.assertAlmostEqual(result["offset_A"], 2.0)
        self.assertAlmostEqual(result["residual_fraction"], 0.02)
        self.assertIsNone(wave.measure_line(x, np.ones_like(x), y))
        self.assertIsNone(wave.measure_line(x[:8], y[:8], y[:8]))

    def test_detector_velocity_and_mask(self):
        spec = self.root / "one.fits"
        image = self.root / "two.fits"
        ref = np.arange(5500.0, 6450.0, 3.0)
        shape = (len(ref), 120)
        counts = np.ones(shape) * 50
        for line in wave.OXYGEN:
            counts += wave.gaussian(ref[:, None] - line, 0, 0, 80, 4.0, 5.0)
        sky = counts.copy()
        counts[:, 50:71] = 1e6
        counts[:, :30] = 1e5
        mask = np.zeros(shape, dtype=int)
        mask[:, :30] = 1
        images = [
            fits.ImageHDU(d, name="DET01-" + k)
            for k, d in [
                ("SCIIMG", counts),
                ("SKYMODEL", sky),
                ("WAVEIMG", np.tile(ref[:, None] * 1.0001, (1, 120))),
                ("BPMMASK", mask),
                ("IVARRAW", np.ones(shape)),
            ]
        ]
        images[0].header["VEL_CORR"] = 1.0001
        fits.HDUList([fits.PrimaryHDU(), *images]).writeto(image)
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.BinTableHDU(
                    Table({"TRACE_SPAT": np.full(len(ref), 60.0)}), name="SPAT1"
                ),
            ]
        ).writeto(spec)
        result, _ = wave.sky(dict(spec=spec, image=image, traces=["SPAT1"]))
        self.assertIn("Sky shift over 3 A", result["flags"])
        for line in result["lines"]:
            self.assertAlmostEqual(line["measurement"]["offset_A"], 4.0, places=4)
            self.assertEqual(line["measurement"]["residual_fraction"], 0.0)

    def test_arc_membership_rejection_and_wrong_solution(self):
        path = self.root / "WaveCalib.fits"
        image = self.root / "two.fits"
        fit = fits.BinTableHDU(
            Table(
                dict(
                    pixel_fit=[[1.0, 3.0, 5.0]],
                    wave_fit=[[4001.0, 4004.0, 4005.0]],
                    ion_bits=[[128, 8, 1]],
                    wave_soln=[4000.0 + np.arange(7)],
                    spec=[np.arange(7)],
                )
            ),
            name="SPAT_ID-2_WAVEFIT",
        )
        fit.header.update(XNORM=6.0, RMS=0.0)
        poly = fits.BinTableHDU(
            Table(
                dict(
                    xval=[np.array([1.0, 3.0, 5.0]) / 6],
                    yval=[[4001.0, 4004.0, 4005.0]],
                    gpm=[[1, 0, 1]],
                )
            ),
            name="SPAT_ID-2_PYPEITFIT",
        )
        poly.header["SUCCESS"] = 1
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.ImageHDU(np.array([2]), name="SPAT_IDS"),
                fit,
                poly,
            ]
        ).writeto(path)
        sol = Table(
            dict(
                SpatOrderID=[2], Nlin=[2], minWave=[4000.0], maxWave=[4006.0], RMS=[0.0]
            )
        )
        fits.HDUList(
            [fits.PrimaryHDU(), fits.BinTableHDU(sol, name="DET01-WAVESOL")]
        ).writeto(image)
        info, _ = wave.read_arc(path, image)
        self.assertEqual(info["rms_A"], 0.0)
        self.assertEqual(info["lines"][0]["ion"], "HeI")
        self.assertFalse(info["lines"][1]["used"])
        self.assertEqual(info["lines"][1]["residual"], -1.0)
        with fits.open(image, mode="update") as hd:
            hd[1].data["Nlin"][0] = 3
        with self.assertRaisesRegex(ValueError, "disagrees"):
            wave.read_arc(path, image)

    def test_masked_native_sampling_and_wings(self):
        x, y = review.spectrum(
            dict(
                wave=[4000, 5000, 6000, 7000],
                flux=[1, 99, 42, 4],
                ivar=[1, 0, 1, 1],
                mask=[1, 1, 0, 1],
            )
        )
        np.testing.assert_allclose(y, [1, np.nan, np.nan, 4])
        signal = np.ones(70)
        signal[abs(np.arange(70) - 35) < 8] = 5.0
        p = Profile(signal, np.zeros_like(signal), {"a": (35, None)})
        self.assertAlmostEqual(review.wing_fraction(p, "a"), 0.2)
        self.assertIsNone(review.wing_fraction(p, "other"))
        p.observed[:] = 0
        self.assertIsNone(review.wing_fraction(p, "a"))

    def test_cache_scope_midpoint_and_off_slit_veto(self):
        target = "ZTF26abcdefg"
        row = dict(
            objectId=target,
            programid=1,
            isdiffpos="t",
            fid=1,
            jd=2460000.5,
            ra=11.0,
            dec=1.0,
            magpsf=19.0,
            sigmapsf=0.05,
            candid=123,
        )
        with patch.object(catalogs.requests, "post") as post:
            post.return_value.json.return_value = [
                {"i:" + k: v for k, v in row.items()} | {"private": "omit"}
            ]
            snap = catalogs.fink_snapshot(target, self.root, False)
        self.assertEqual(len(snap["data"]), 1)
        self.assertNotIn("private", snap["data"][0])
        base = dict(
            seconds=100.0, utc="2023-02-25T00:00:00", visit=dict(status="INSIDE")
        )
        frames = {
            "a": base,
            "b": dict(base, seconds=300.0, visit=dict(status="OUTSIDE")),
        }
        panel = dict(
            path=self.root / "coadd.fits",
            target=target,
            members=[("a", "trace1"), ("b", "trace2")],
        )
        result = dict(
            status="consistent",
            flags=[],
            delta_gr=0.0,
            bands=dict(g=dict(delta_mag=0.0, ratio=1.0)),
        )
        with patch.object(review.phot, "filters", return_value=[]), patch.object(
            review.phot, "validate", return_value=result
        ) as validate:
            report, _, _ = review.photometry(panel, frames, self.root)
        self.assertAlmostEqual(validate.call_args.args[-1], 60000.0 + 125 / 86400)
        self.assertEqual(report["provider"], "Fink")
        self.assertEqual(report["status"], "identity_unverified")
        self.assertNotIn("delta_gr", report)
        self.assertNotIn("delta_mag", report["bands"]["g"])

        frames["a"]["visit"] = dict(status="OUTSIDE")
        result = dict(status="consistent", flags=[], delta_gr=0.1,
                      bands=dict(g=dict(delta_mag=0.1, ratio=1.1)))
        with patch.object(review.phot, "filters", return_value=[]), patch.object(
            review.phot, "validate", return_value=result
        ):
            report, _, _ = review.photometry(panel, frames, self.root)
        self.assertEqual(report["status"], "outside_slit")
        self.assertEqual(report["flags"], ["outside_slit"])
        self.assertNotIn("delta_gr", report)
        self.assertNotIn("delta_mag", report["bands"]["g"])
        self.assertNotIn("ratio", report["bands"]["g"])

    def test_coadd_photometry_warning_is_not_an_exposure_measurement(self):
        frame = dict(target="Test", role="Science", visit=None, image=None, spec=None, traces={})
        panel = dict(extension=1, title="Test", members=[("a", "trace")],
                     path=self.root / "combined.fits")
        photo = dict(flags=["flux_mismatch"], status="review")
        issues = []
        with patch.object(review, "compare_members", return_value=None), patch.object(
            review, "photometry", return_value=(photo, None, self.root / "missing")
        ), patch.object(review, "save", return_value=None):
            result, _ = review.review(
                self.root, "2026-12-19", {"a": frame}, [panel], self.root, self.root, issues
            )
        self.assertEqual(result["exposures"]["a"]["flags"], review.initial_flags(frame))
        self.assertEqual(result["coadds"]["combined.fits"]["photometry"], photo)
        self.assertIn("flux mismatch", issues[0])

    def test_exposure_flags_follow_used_trace(self):
        f = dict(
            visit=dict(status="OUTSIDE"),
            image=True,
            spec=True,
            role="Science",
            traces={
                "SPAT1": dict(used=["combined"], sn=20, flux=True),
                "SPAT2": dict(used=[], sn=2, flux=False),
            },
        )
        self.assertEqual(review.initial_flags(f), ["Placement OUTSIDE"])
        f["traces"]["SPAT1"]["used"] = []
        self.assertIn("SPAT2 low or missing S/N", review.initial_flags(f))

    def test_stale_host_trial_rejected(self):
        trial = self.root / "trial.fits"
        h = fits.Header(
            dict(
                QAONLY=True,
                FILENAME="raw.fits",
                TARGET="ZTF",
                TRACEID="SPAT1",
                SHA1D="old",
            )
        )
        fits.PrimaryHDU(header=h).writeto(trial)
        with self.assertRaisesRegex(ValueError, "input changed"):
            review.host_trial(
                trial,
                dict(
                    raw=Path("raw.fits"),
                    target="ZTF",
                    traces=["SPAT1"],
                    spec=trial,
                    image=trial,
                ),
            )
