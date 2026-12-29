"""Regression cases for observational diagnostics and reduction safeguards."""

from pathlib import Path
from unittest import TestCase, mock
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.special import betaln

from scripts import acquisition_geometry as geom, calibration_audit, coadd_qc
from scripts.trace_review import contamination as qa


class ContaminationTests(TestCase):
    def test_components_deblend_and_preserve_missing_core(self):
        w = np.arange(6000.0, 6020.0)
        x = np.arange(-28, 29)
        alpha = (4 * (w / 6000) ** -0.2 / (2 * np.sqrt(2 ** (1 / 3.4) - 1)))[:, None]
        point = (
            750 * (1 + (x / alpha) ** 2) ** -3.4 / (alpha * np.exp(betaln(0.5, 2.9)))
        )
        host = 15 * np.exp(-4 * np.log(2) * (x / 26) ** 2)
        data = point + host + 3 + x / 16
        data[1, 28] = np.nan
        e = dict(
            wave_vacuum=w,
            trace=np.full(w.shape, 28.0),
            rectified_sky_subtracted=data,
            rectified_variance=np.ones_like(data),
            sky_valid=np.ones(len(w), bool),
        )
        s = {}
        result = qa.decompose(e, dict(seeing_px=4), s)
        self.assertEqual(result["rows"], len(w))
        np.testing.assert_allclose(s["component_point"][0], point[0])
        np.testing.assert_allclose(s["component_extended"][0], host)
        np.testing.assert_allclose(s["component_residual"][0], 0, atol=1e-10)
        self.assertTrue(np.isnan(s["inner_point"][1]))
        self.assertIn("reason", qa.decompose(e, dict(seeing_px=22), {}))

    def test_independent_peer_and_line_window_are_separate(self):
        w = np.arange(6464.0, 6666.0, 2)
        mask = np.zeros((len(w), 31), int)
        mask[50, 15] = 2
        mask[51, 15] = 256
        mask[50, 0] = 2
        orig = mask.copy()
        runs = qa.rejected(
            dict(
                mask=mask,
                trace=np.full(len(w), 15),
                wave=np.broadcast_to(w[:, None], mask.shape),
            )
        )
        self.assertEqual(runs[0]["pixels"], 1)
        np.testing.assert_array_equal(mask, orig)
        r = dict(
            raw="a",
            cr_runs=runs,
            seed=0.0,
            velocity_factor=1,
            arc_fwhm_A=16,
            placement="OUTSIDE",
        )
        one = qa.visit([(r, {})])["a"]["cr_audit"]
        self.assertEqual(one["tested"], 0)
        self.assertEqual(one["overlaps"][0]["windows"], ["Halpha_NII"])
        s = dict(
            w=w,
            r6_counts=40 * np.exp(-0.5 * ((w - 6564) / 5) ** 2),
            r6_sigma=np.ones(len(w)),
        )
        b = dict(r, raw="b", cr_runs=[])
        a = qa.visit([(r, {}), (b, s)])["a"]["cr_audit"]
        self.assertEqual(a["flags"][0]["peer"], "b")
        s["r6_sigma"][50] = np.nan
        self.assertFalse(qa.audit_masks(r, [(b, s)])["flags"])

    def nebular(self, raw, factor=1.0, amplitude=20):
        w = np.arange(4650.0, 5250.0, 2)
        y = np.full(len(w), 10.0)
        for center, height in [
            (4862.68, 25),
            (4960.295, amplitude / 2.98),
            (5008.24, amplitude),
        ]:
            y += height * np.exp(-0.5 * ((w - center * 1.01 / factor) / 6) ** 2)
        return (
            dict(
                raw=raw,
                placement="",
                basis="Provisional system",
                target="same",
                velocity_type="heliocentric",
                velocity_factor=factor,
                arc_fwhm_A=15,
                seed=1.01 / factor - 1,
            ),
            dict(w=w, r10_counts=y, r10_sigma=np.ones(len(w))),
        )

    def test_joint_velocity_and_gates(self):
        a, b = self.nebular("a"), self.nebular("b", 1.0001)
        result = qa.joint_redshift([a, b])
        self.assertAlmostEqual(result["z"], 0.01, places=5)
        self.assertEqual(result["exposures"], 2)
        self.assertEqual(result["groups"], ["Hbeta", "OIII"])
        self.assertNotIn("z", qa.joint_redshift([a, a]))
        a[0]["placement"] = "OUTSIDE"
        self.assertNotIn("z", qa.joint_redshift([a]))
        b[1]["r10_counts"][b[1]["w"] > 4980] = np.nan
        self.assertNotIn("z", qa.joint_redshift([b]))

    def test_marginal_lines_require_repeats(self):
        items = [self.nebular(name, amplitude=2.3) for name in ("a", "b")]
        self.assertNotIn("z", qa.joint_redshift(items[:1]))
        result = qa.joint_redshift(items)
        self.assertIn("z", result)
        self.assertTrue(any(p["support"] == "repeat" for p in result["parts"]))

    def test_unresolved_injections_use_local_resolution_and_valid_cores(self):
        from scripts.nightly_line_limits import unresolved

        w = np.arange(4490.0, 6010.0, 2)
        r = dict(placement="", basis="Provisional system", seed=0.0, emission={})
        data = dict(
            w=w,
            em_contrast=np.zeros_like(w),
            em_contrast_err=np.ones_like(w),
            lsf_wave=np.array([4610, 4750, 4800]),
            lsf_values=np.array([14, 15, 16]),
        )
        result = unresolved(r, data)
        self.assertAlmostEqual(result["He II 4686"]["fraction"], 0.95, delta=.028)
        self.assertEqual(result["Hβ"]["fwhm_A"], 15)
        self.assertNotIn("upper_counts", result["C IV 5801/5812"])
        data["em_contrast"][abs(w - 4687) < 5] = 100.0
        data["em_contrast_err"][abs(w - 4863) < 5] = np.nan
        self.assertFalse(any("upper_counts" in t for t in unresolved(r, data).values()))
        self.assertFalse(unresolved(dict(r, placement="REVIEW"), data))

    def test_limits_only_on_supported_nondetections(self):
        w = np.arange(6330.0, 6800.0, 3)
        narrow = dict(center_shift_A=0, observed_narrow_fwhm_A=15)
        fit = dict(best="gaussian", tests=dict(gaussian=dict(narrow=narrow)))
        r = dict(
            seed=0.0,
            lsf_A=15,
            emission=dict(
                summary="No significant central wing excess", fits=dict(contrast=fit)
            ),
        )
        s = dict(
            w=w,
            em_contrast=np.zeros_like(w),
            em_contrast_err=np.ones_like(w),
            em_contrast_used=np.ones(len(w), bool),
        )
        a = qa.limits(r, s)
        self.assertEqual(a, qa.limits(r, s))
        self.assertEqual(len(a["tests"]), 3)
        for t in a["tests"]:
            self.assertGreater(t["upper_counts"], 0)
            # Independent validation and estimation samples both have Monte Carlo error.
            error = np.sqrt(2 * .95 * .05 / a["draws"])
            self.assertLess(abs(t["fraction"] - .95), 4 * error)
        s["em_contrast_err"] *= 2
        self.assertAlmostEqual(
            qa.limits(r, s)["tests"][0]["upper_counts"],
            2 * a["tests"][0]["upper_counts"],
        )
        r["emission"]["summary"] = "Inconclusive"
        self.assertNotIn("tests", qa.limits(r, s))


class ReductionAuditTests(TestCase):
    def test_sparse_geometry(self):
        w = WCS(naxis=2)
        w.wcs.crpix = [250.0, 250.0]
        w.wcs.cd = np.diag([-0.21, 0.21]) / 3600
        w.wcs.crval = [125.0, 20.0]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        stars = np.array(
            [[45.0, 60.0], [210.0, 35.0], [410.0, 90.0], [450.0, 380.0], [50.0, 340.0]]
        )
        offset = np.array([5.0, -12.0])
        with mock.patch.object(
            geom, "gaia_pixels", return_value=stars
        ), mock.patch.object(
            geom, "peaks", return_value=stars + offset
        ) as peaks, mock.patch.object(
            geom, "_offset", return_value=offset
        ), mock.patch.object(
            geom, "centroid", side_effect=lambda d, x, y: [x, y]
        ):
            fit, _, n, rms = geom.sparse_registration(None, w, None, None, [125, 20])
            self.assertEqual(n, 5)
            self.assertLess(rms, 0.001)
            np.testing.assert_allclose(
                fit.all_world2pix([[125.0, 20.0]], 0)[0], 249 + offset
            )
            peaks.return_value = stars[:3]
            with self.assertRaises(ValueError):
                geom.sparse_registration(None, w, None, None, [125, 20])

    def test_response_age_and_identity(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "sens").mkdir()
            frame = root / "one.fits"
            resp = root / "sens" / "r.fits"
            fits.PrimaryHDU(header=fits.Header(dict(MJD=60001.0))).writeto(frame)
            fits.PrimaryHDU(
                header=fits.Header({"DATE-OBS": "2023-02-25T00:00:00"})
            ).writeto(resp)
            calibration_audit.record_response(frame, resp)
            audit = calibration_audit.provenance(frame, root)
            self.assertTrue(audit["verified"])
            self.assertAlmostEqual(audit["age_hours"], 24)
            self.assertTrue(audit["warning"])
            fits.setval(resp, "MODIFIED", value=True)
            self.assertIn(
                "changed", calibration_audit.provenance(frame, root)["warning"]
            )

    def test_standard_shape_normalisation(self):
        a = dict(
            star="star", file="a", rate=[1.0, 2.0, 2.0], transmission=[0.4, 0.8, 0.8]
        )
        b = dict(a, file="b", rate=[3.0, 3.0, 3.0], transmission=[0.9, 0.9, 0.9])
        a["rate"][2] = 2.2
        a["transmission"][2] = 0.88
        (pair,) = calibration_audit.repeat_standards([a, b, dict(b, star="different")])
        self.assertGreater(pair["before_pct"], 0)
        self.assertAlmostEqual(pair["after_pct"], 0)

    def test_default_replay_identifies_coadd_and_inputs(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            p = root / "spec1d_a.fits"
            p.write_bytes(b"original")
            coadd = root / "out.fits"
            h = fits.Header(dict(PYP_SPEC="not_alfosc", DISPNAME="Grism_4"))
            h.add_history("PypeIt Coadded 1 objects from 1 spec1d files")
            h.add_history('From "spec1d_a.fits"SPAT0240-SLIT0250-DET01')
            fits.PrimaryHDU(header=h).writeto(coadd)
            inputs = [(p, "SPAT0240-SLIT0250-DET01")]
            original = coadd.read_bytes()
            result = dict(state="cycle", passes=4, changing=[])
            with mock.patch.object(coadd_qc, "audit", return_value=result):
                coadd_qc.record_replay(inputs, coadd)
            self.assertEqual(coadd.read_bytes(), original)
            self.assertEqual(coadd_qc.read_replay(inputs, coadd), result)
            p.write_bytes(b"edited")
            with self.assertRaises(ValueError):
                coadd_qc.read_replay(inputs, coadd)
            p.write_bytes(b"original")
            fits.setval(coadd, "MODIFIED", value=True)
            with self.assertRaises(ValueError):
                coadd_qc.read_replay(inputs, coadd)

    def test_only_cycles_recover(self):
        def save(path, overwrite):
            fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU()]).writeto(path)

        obj = SimpleNamespace(par={}, save=save)
        w = np.arange(5.0)
        result = (w, w, w, w + 1, np.ones(5, bool))
        pixels = [dict(exposure=1, index=2)]
        with TemporaryDirectory() as d, mock.patch.object(
            coadd_qc, "load", return_value=(obj, [])
        ), mock.patch.object(coadd_qc, "prepare", return_value=()), mock.patch.object(
            coadd_qc, "replay"
        ) as stock, mock.patch.object(
            coadd_qc, "reject"
        ) as retry:
            output = Path(d) / "out.fits"
            stock.return_value = dict(state="stable")
            self.assertFalse(coadd_qc.stabilize([], output))
            stock.return_value = dict(state="limit")
            with self.assertRaises(ValueError):
                coadd_qc.stabilize([], output)
            self.assertFalse(output.exists())
            retry.assert_not_called()
            stock.return_value = dict(state="cycle", period=2, changing=pixels)
            retry.return_value = result, dict(
                state="stable", passes=3, rejected_at_stop=pixels
            )
            self.assertTrue(coadd_qc.stabilize([], output))
            self.assertEqual(json.loads(fits.getheader(output)["REJFINAL"]), [[1, 2]])
            with self.assertRaises(FileExistsError):
                coadd_qc.stabilize([], output)
