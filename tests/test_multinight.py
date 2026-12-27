"""Cross-night failure modes, independent of the observing archive."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch, Mock
import json

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import requests

from scripts import acquisition_geometry as geom, acquisition_catalogs as cats
from scripts import sky_retry, nightly_review, reduce_checked
from scripts.alfosc_qc import SkyFailure
from scripts.trace_review import slit, halpha
from scripts.trace_review.nightly import repeat_flanks
from click.testing import CliRunner


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "science"
        self.evidence = self.folder / "reduction-evidence"
        self.evidence.mkdir(parents=True)
        self.ds = self.root / "night.pypeit"
        self.ds.write_text(f"scidir = {self.folder}\nqadir = QA/night\n")
        hdr = fits.Header(
            dict(BINNING="1,1", PYP_SPEC="not_alfosc", DISPNAME="Grism_4", FILENAME="A")
        )
        fits.HDUList(
            [
                fits.PrimaryHDU(header=hdr),
                fits.ImageHDU(np.zeros((3, 500)), name="DET01-SCIIMG"),
                fits.BinTableHDU.from_columns(
                    [fits.Column(name="spat_id", array=[250], format="J")],
                    name="DET01-SLITS",
                ),
            ]
        ).writeto(self.folder / "spec2d_A.fits")
        (self.evidence / "capture.json").write_text(
            json.dumps(
                dict(
                    status="complete",
                    errors=[],
                    products={"spec2d_A.fits": "hash"},
                    passes=[dict(raw="A", file="sky.npz")],
                )
            )
        )

    def test_require_mask_evidence_and_centered_window(self):
        for count in (0, 20, 99):
            np.savez(self.evidence / "sky.npz", sky_input=np.arange(100) < count)
            with self.assertRaises(ValueError):
                sky_retry.regions(self.folder, 249, 4, ["A"])
        np.savez(self.evidence / "sky.npz", sky_input=np.arange(100) < 15)
        self.assertEqual(sky_retry.regions(self.folder, 249, 4, ["A"]), "8:30,70:92")
        with self.assertRaises(ValueError):
            sky_retry.regions(self.folder, 210, 4, ["A"])

    def test_exclude_neighbours(self):
        hdus = [fits.PrimaryHDU()]
        for x in (65, 245, 435):
            hdu = fits.ImageHDU(name=f"SPAT{x}")
            hdu.header["HIERARCH SPAT_PIXPOS"] = x
            hdus.append(hdu)
        fits.HDUList(hdus).writeto(self.folder / "spec1d_A.fits")
        self.assertEqual(sky_retry.regions(self.folder, 244, 4, []), "18:42,58:82")

    def test_failed_retry_restores_first_products(self):
        def run(*args):
            self.evidence.mkdir(parents=True)

        with self.assertRaisesRegex(ValueError, "still negative"):
            sky_retry.retry(
                self.ds,
                249,
                4,
                SkyFailure("negative"),
                run,
                Mock(side_effect=ValueError("still negative")),
            )
        self.assertTrue((self.folder / "spec2d_A.fits").exists())
        self.assertTrue((self.root / ".science-failed-retry").exists())

    def test_success_records_review(self):
        def run(*args):
            self.evidence.mkdir(parents=True)

        sky_retry.retry(
            self.ds, 249, 4, SkyFailure("negative"), run, Mock(return_value={})
        )
        self.assertTrue((self.root / ".science-first/spec2d_A.fits").exists())
        flags = nightly_review.initial_flags(
            dict(
                role="Science",
                visit=dict(status="INSIDE"),
                image=True,
                spec=self.folder / "spec1d_A.fits",
                traces={},
            )
        )
        self.assertIn("Sky retry / review flux", flags)

    def test_manual_options_standards_and_checks_never_retry(self):
        for flags in (
            ["--check-only"],
            ["--no-sky-retry"],
            ["--sky-spacing", "1.0"],
            ["--boxcar-radius", "1.5"],
            ["--sky-regions", "5:42"],
            [],
        ):
            ds = self.ds if flags else self.root / "night-STD-Star.pypeit"
            ds.touch()
            with patch.object(reduce_checked, "run_dataset"), patch.object(
                reduce_checked, "check_dataset", side_effect=SkyFailure("negative")
            ), patch.object(reduce_checked, "retry") as retry:
                result = CliRunner().invoke(
                    reduce_checked.main,
                    [str(ds), "--no-acquisition", "--spat", "249", *flags],
                )
                self.assertIn("negative", result.output)
                retry.assert_not_called()


class Registration(unittest.TestCase):
    def test_mirror_cone(self):
        for ra in (15, 20):
            data = f"source_id,ra,dec,pmra,pmdec,phot_g_mean_mag\n1,{ra},3,0,0,12\n".encode()
            with patch.object(
                cats, "get", side_effect=[requests.HTTPError(), Mock(content=data)]
            ) as get:
                if ra == 15:
                    self.assertEqual(cats.gaia(15, 3), data)
                else:
                    with self.assertRaises(ValueError):
                        cats.gaia(15, 3)
                self.assertIn("gaia.dr3lite", get.call_args.kwargs["params"]["QUERY"])

    def test_large_offset_unique_stars(self):
        w = WCS(naxis=2)
        w.wcs.crpix = [250, 250]
        w.wcs.cd = np.eye(2) * 0.214 / 3600
        w.wcs.crval = [22, 17]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        stars = np.random.default_rng(128).uniform(45, 430, (12, 2))
        shift = [81, 136]
        with patch.object(geom, "peaks", return_value=stars + shift), patch.object(
            geom, "centroid", side_effect=lambda d, x, y: np.array([x, y])
        ), patch.object(geom, "gaia_pixels", return_value=stars):
            fit, _, n, rms = geom.solve(None, w, None, None, [22, 17], deep=True)
            self.assertGreaterEqual(n, 6)
            self.assertLess(rms, 0.001)
            np.testing.assert_allclose(fit.wcs.crpix, w.wcs.crpix + shift)
            with patch.object(
                geom, "peaks", return_value=stars[:5] + shift
            ), self.assertRaises(ValueError):
                geom.solve(None, w, None, None, [22, 17], deep=True)


class LineChecks(unittest.TestCase):
    def test_matched_signed_contrast(self):
        x = np.arange(-17, 18)
        packet = dict(
            profile=np.where(x > 3, 12.0, 4.0),
            error=np.ones(35),
            continuum=np.full(35, 10.0),
            continuum_error=np.full(35, 0.5),
        )
        packet["profile"][10] = np.nan
        r = slit._extent(packet, x, None, None)
        self.assertEqual(r["status"], "inconclusive")
        a = r["asymmetry"]
        self.assertEqual(a["difference"], 48)
        self.assertAlmostEqual(a["sigma"], np.sqrt(12))
        self.assertGreater(a["relative_snr"], 3)
        packet["continuum"] = np.where(x > 3, 30.0, 10.0)
        self.assertAlmostEqual(
            slit._extent(packet, x, None, None)["asymmetry"]["relative_snr"], 0
        )

    def test_repeat_requires_common_window_and_placement(self):
        a = dict(seed=0.1, asymmetry=dict(snr=-5))
        self.assertIn("Negative", repeat_flanks([a, a]))
        for other in (
            dict(placement="Outside slit"),
            dict(seed=0.2),
            dict(asymmetry=None),
            dict(asymmetry=dict(snr=5)),
            dict(basis="Extraction-mask trial seed"),
        ):
            self.assertNotIn("stronger", repeat_flanks([a, dict(a, **other)]))

    def test_simulations_are_local(self):
        sim = dict(injections=[dict(fraction_above_null95=0.7)], sky_residual_vectors=3)
        t = dict(simulations=sim, status="review broad excess")
        r = halpha.validate_trials(
            dict.fromkeys(
                ["nominal", "small", "wide", "seeing", "saved_sky", "curved"], t
            )
        )
        self.assertEqual(r["summary"], "Weak injection recovery")
        self.assertNotIn("accepted_broad", r)


class WideRegistration(unittest.TestCase):
    def test_translation_keeps_scale_and_rejects_high_combined_rms(self):
        w = WCS(naxis=2)
        w.wcs.crpix = [250, 250]
        w.wcs.cd = np.eye(2) * 0.214 / 3600
        w.wcs.crval = [22, 17]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        stars = np.random.default_rng(128).uniform(45, 430, (12, 2))
        shift = [8, -4]
        with patch.object(
            geom, "peaks", side_effect=[stars + shift, stars] * 2
        ), patch.object(
            geom, "centroid", side_effect=lambda d, x, y: np.array([x, y])
        ), patch.object(
            geom, "gaia_pixels", return_value=stars
        ):
            fit, _, matches, rms, direct, agreement = geom.transfer(
                None, w, None, None, [22, 17], None, w, 0.12
            )
            self.assertGreaterEqual(matches, 6)
            self.assertGreaterEqual(direct, 3)
            self.assertLess(agreement, 0.001)
            self.assertAlmostEqual(rms, 0.12)
            np.testing.assert_allclose(fit.wcs.crpix, w.wcs.crpix + shift)
            np.testing.assert_allclose(fit.wcs.cd, w.wcs.cd)
            with self.assertRaises(ValueError):
                geom.transfer(None, w, None, None, [22, 17], None, w, 0.21)

    def test_indirect_alignment_cannot_certify_placement(self):
        from scripts import acquisition as qa

        w = WCS(naxis=2)
        w.wcs.crpix = [101, 101]
        w.wcs.cd = np.eye(2) * 0.214 / 3600
        w.wcs.crval = [22, 17]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        header = dict(
            ALAPRTNM="Slit_1.0", FILENAME="frame", DATE_OBS="2025-01-01", EXPTIME=10
        )
        header["DATE-OBS"] = header.pop("DATE_OBS")
        image = np.zeros((200, 200))
        stats = dict(stem="test")
        with patch.object(
            qa.geom, "frame", return_value=(image, w, header)
        ), patch.object(
            qa.geom, "measure_slit", return_value=(100, 4, None, None)
        ), patch.object(
            qa.geom, "direct_shift", return_value=np.zeros(2)
        ), patch.object(
            qa.geom,
            "solve",
            side_effect=[
                ValueError(),
                ValueError(),
                (w, 0.214, 9, 0.03),
                (w, 0.214, 9, 0.03),
            ],
        ), patch.object(
            qa.geom, "transfer", return_value=(w, 0.214, 7, 0.05, 4, 0.03)
        ), patch.object(
            qa,
            "references",
            return_value=([22, 17], "", "TNS", np.empty((0, 2)), True, None),
        ), patch.object(
            qa, "export"
        ), patch.object(
            qa.geom, "cutouts", return_value=([None], None)
        ):
            qa.analyze(
                Path("."), [header] * 3, header, Path("."), True, Path("."), stats, []
            )
        self.assertEqual(stats["status"], "REVIEW")
        self.assertEqual(stats["registration"], "wide transfer")
