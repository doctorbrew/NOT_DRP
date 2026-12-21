"""Spatial and response diagnostics use FITS evidence, never engine plots."""

from pathlib import Path
import tempfile
import unittest

from astropy.io import fits
from astropy.table import Table
import numpy as np

from scripts import nightly_qc as qc
from scripts import nightly_log


class NightlyQC(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.day = "2026-01-31"
        self.wave = np.broadcast_to(
            np.array([4100.0, 4800.0, 5500.0, 7000.0])[:, None], (4, 8)
        )
        self.sky = np.ones_like(self.wave) * 10
        self.image = self.sky + np.arange(8)
        self.mask = np.zeros_like(self.wave, dtype=int)
        self.mask[0, 2] = 4
        self.image[0, 2] = 1e6
        self.mask[:2, 7] = 1

    def test_masked_detector_means_and_curved_aperture(self):
        traces = {"one": (np.array([2.0, 3.0, 4.0, 5.0]), 1.0)}
        blue, mid, red = qc.spatial_bands(
            self.image, self.sky, self.wave, self.mask == 0, traces
        )
        self.assertEqual(blue.observed[2] - blue.sky[2], 2.0)
        self.assertTrue(np.isnan(blue.observed[7]) and np.isnan(blue.sky[7]))
        self.assertEqual(mid.apertures["one"][0], 4)
        self.assertEqual(red.apertures["one"][0], 5)
        centre, coverage = blue.apertures["one"]
        self.assertEqual(centre, 2.5)
        np.testing.assert_allclose(coverage, [0, 0.25, 0.75, 0.75, 0.25, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "No unmasked"):
            qc.spatial_bands(self.image, self.sky, self.wave, self.mask < 0, traces)

    def test_pixel_radius_versions_and_missing_geometry(self):
        image = self.root / "spec2d.fits"
        spec = self.root / "spec1d.fits"
        fits.HDUList(
            [fits.PrimaryHDU()]
            + [
                fits.ImageHDU(array, name="DET01-" + key)
                for key, array in [
                    ("SCIIMG", self.image),
                    ("SKYMODEL", self.sky),
                    ("WAVEIMG", self.wave),
                    ("BPMMASK", self.mask),
                    ("IVARRAW", np.ones_like(self.wave)),
                ]
            ]
        ).writeto(image)
        names = ["SPAT1", "SPAT2", "SPAT3", "SPAT4"]
        hdus = [fits.PrimaryHDU()]
        for i, name in enumerate(names):
            trace = fits.BinTableHDU(
                Table(
                    {"TRACE_SPAT": [3.0] * 4, "TRACE_SPEC": np.arange(4) + int(i == 3)}
                ),
                name=name,
            )
            trace.header["HIERARCH BOX_R_ASEC"] = 1.5
            if i < 2:
                trace.header[("HIERARCH BOX_R_PIX", "HIERARCH BOX_RADIUS")[i]] = 1.0
            hdus.append(trace)
        fits.HDUList(hdus).writeto(spec)
        issues = []
        bands, traces = qc.read_profiles(
            dict(image=image, spec=spec, raw=image, traces=names), issues
        )
        self.assertEqual(traces, names[:3])
        self.assertEqual(len(issues), 2)
        for band in bands:
            for name in traces[:2]:
                self.assertAlmostEqual(band.apertures[name][1].sum(), 2.0)
            self.assertIsNone(band.apertures["SPAT3"][1])

    def test_response_masks_and_model(self):
        path = self.root / "response.fits"
        wave = np.array([3900.0, 4300.0, 4900.0, 6100.0, 9500.0])
        table = Table(
            {
                "SENS_" + k: [v]
                for k, v in dict(
                    WAVE=wave,
                    ZEROPOINT=np.ones(5),
                    ZEROPOINT_GPM=[True, False, True, True, True],
                    FLUXED_STD_WAVE=wave,
                    FLUXED_STD_FLAM=np.arange(5.0),
                    FLUXED_STD_FLAM_IVAR=[1.0, 1.0, 0.0, 1.0, 1.0],
                    FLUXED_STD_MASK=[True, False, True, True, True],
                    STD_MODEL_FLAM=np.ones(5),
                ).items()
            }
        )
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.BinTableHDU(table, name="SENS"),
                fits.ImageHDU(wave, name="WAVE"),
                fits.ImageHDU(np.ones(5), name="ZEROPOINT"),
                fits.ImageHDU(np.array([0.0, -1.0, 0.2, 0.3, 0.2]), name="THROUGHPUT"),
            ]
        ).writeto(path)
        measured, fit, through, flux, model = qc.response_curves(path)
        self.assertTrue(np.isnan(measured[1][1]) and np.isnan(through[1][1]))
        self.assertAlmostEqual(through[1][2], 20)
        np.testing.assert_allclose(flux[1], [np.nan, np.nan, np.nan, 3, np.nan])
        self.assertEqual(model[1][2], 1.0)

    def test_stock_qa_artifacts_are_excluded_even_when_qc_fails(self):
        raw = self.root / "raw" / self.day
        raw.mkdir(parents=True)
        name = "AL001.fits"
        h = fits.Header(
            dict(
                FILENAME=name,
                OBJECT="Star",
                OBS_MODE="SPECTROSCOPY",
                IMAGECAT="CALIB",
                IMAGETYP="STD",
                ALGRNM="Grism_#4",
                ALAPRTNM="Slit_1.0",
            )
        )
        h["DATE-OBS"] = "2026-01-31T22:00:00"
        fits.PrimaryHDU(header=h).writeto(raw / name)
        h.update(
            PYP_SPEC="not_alfosc", TARGET="Star", DISPNAME="Grism_4", DECKER="Slit_1.0"
        )
        folder = self.day + "-STD-Star"
        sci = self.root / "sci" / folder
        sci.mkdir(parents=True)
        fits.HDUList(
            [fits.PrimaryHDU(header=h), fits.BinTableHDU(name="SPAT001")]
        ).writeto(sci / "spec1d_test.fits")
        qa = self.root / "QA" / folder
        (qa / "PNGs").mkdir(parents=True)
        (qa / "PNGs" / "AL001-x_obj_prof.png").write_bytes(b"engine")
        (qa / "stock.html").touch()
        sens = self.root / "sens"
        sens.mkdir()
        (sens / "sens_QA.pdf").touch()
        fits.PrimaryHDU(header=h).writeto(sens / "sens.fits")
        html = nightly_log.build(self.day, self.root).read_text()
        self.assertIn("Response preview unavailable", html)
        self.assertIn("sens.fits", html)
        for engine in ["stock.html", "sens_QA.pdf", "obj_prof", "image/png"]:
            self.assertNotIn(engine, html)
