"""Cross-stage regressions for ALFOSC identity, masks and derived spectra."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from astropy.io import fits
from astropy.table import Table
import numpy as np
from click.testing import CliRunner

from scripts import combine_spectra, fritz_upload, identity, nightly_log, repeat_review
from scripts.trace_review import contamination, products


class Products(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        frame = {k: root / (k + ".fits") for k in ("raw", "image", "spec")}
        fits.PrimaryHDU(header=fits.Header(dict(EXPTIME=600))).writeto(frame["raw"])
        frame["image"].write_bytes(b"detector")
        w = np.arange(5000.0, 5300.0)
        ones = np.ones(len(w))
        good = np.ones(len(w), bool)
        good[3] = False
        d = Table(
            dict(
                BOX_WAVE=w,
                BOX_MASK=good,
                BOX_FLAM_IVAR=ones,
                BOX_COUNTS=ones,
                BOX_FLAM=2 * ones,
                OPT_MASK=good,
                OPT_FLAM_IVAR=ones,
                OPT_FLAM=15 * ones,
            )
        )
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(d, name="SPAT0010")]).writeto(
            frame["spec"]
        )
        np.savez(
            root / "trace.npz",
            w=w,
            point_counts=4 * ones,
            point_error=ones,
            point_systematic=ones / 2,
            point_supported=good,
        )
        record = dict(
            inputs={k: products.digest(p) for k, p in frame.items()},
            trace="SPAT0010",
            placement="",
            contrast={"accepted": True},
            components={"rows": 300},
            seeing_px=4,
            first_row=0,
            velocity_factor=1.0,
            raw="raw.fits",
            target="target",
            velocity_type="observed",
        )
        (root / "trace.json").write_text(json.dumps(record))
        (root / "hashes.json").write_text(
            json.dumps({p.name: products.digest(p) for p in root.glob("trace.*")})
        )
        model = dict(
            trace="SPAT0010",
            status="INSIDE",
            wave_A=[5000.0, 5300.0],
            transmission=[0.5, 0.5],
            transmission_spread=[0.02, 0.02],
        )
        frame.update(
            identity=dict(placement="INSIDE", trace=record["trace"]),
            trace_review=dict(folder=root, record=record),
            checks=dict(slit_loss=model),
        )
        self.frame = frame

    def test_default_and_absolute_spectra(self):
        native = products.publish(self.frame)
        self.assertNotIn("slit_corrected", native)
        self.assertFalse(any(self.frame["raw"].parent.glob("slit_corrected*")))
        result = products.publish(self.frame, True)
        for key, factor in [("host_subtracted", 1), ("slit_corrected", 2)]:
            with fits.open(result[key]["path"], checksum=True) as hd:
                self.assertEqual(hd[0].header["SLITCOR"], factor == 2)
                self.assertEqual(hd[0].header["HOSTSUB"], True)
                data = hd["SPECTRUM"].data
                self.assertFalse(data["VALID"][3])
                self.assertTrue(np.isnan(data["FLUX"][3]))
                self.assertEqual(data["FLUX"][5], factor * 8)
                self.assertEqual(data["ERROR"][5], factor * 2)
                self.assertEqual(data["ORIGINAL_OPT"][5], 15)
                self.assertTrue(all(h.verify_checksum() == 1 for h in hd))
        self.assertEqual(
            products.digest(self.frame["spec"]),
            self.frame["trace_review"]["record"]["inputs"]["spec"],
        )

    def test_identity_failures_and_changed_parents(self):
        for state in ("OUTSIDE", "UNREGISTERED", "REVIEW"):
            self.frame["identity"]["placement"] = state
            self.assertIn("reason", products.publish(self.frame, True))
        self.frame["identity"].update(placement="INSIDE", trace="other")
        self.assertIn("reason", products.publish(self.frame, True))
        self.frame["identity"]["trace"] = "SPAT0010"
        self.frame["image"].write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "Changed reduction"):
            products.publish(self.frame, True)

    def test_no_extrapolation_or_extreme_gain(self):
        w = np.array([3999.0, 4000.0, 5000.0, 6000.0, 9001.0])
        y = np.ones_like(w)
        model = dict(
            wave_A=[4000, 5000, 6000, 9000],
            transmission=[0.19, 0.3, 0.7, 0.8],
            transmission_spread=[0.01, 0.16, 0.03, 0.01],
        )
        flux, error, spread, t = products.correct(w, y, y, y, model)
        np.testing.assert_array_equal(
            np.isfinite(flux), [False, False, False, True, False]
        )
        self.assertGreater(spread[3], error[3])


class Safeguards(TestCase):
    def test_rejection_coverage_is_not_binary(self):
        run = dict(lo=5000, hi=5015, near_core=True)
        r = dict(raw="a", cr_runs=[run], velocity_factor=1, arc_fwhm_A=15)
        peer = dict(r, raw="b")
        data = dict(w=[], r6_counts=[], r6_sigma=[])
        for scores, field in [
            ([1.0, None, 2.0], "partial"),
            ([1.0, 2.0, 3.0], "full"),
            ([None] * 3, "missing"),
        ]:
            with patch.object(contamination, "peer_line", side_effect=scores):
                report = contamination.audit_masks(r, [(peer, data)])
                self.assertEqual(report[field], 1)
                self.assertEqual(report["runs"], 1)

    def test_rotation_and_geometry(self):
        items = [({}, {}, a) for a in [82.0, 268.0, 130.0]]
        self.assertEqual([x[-1] for x in repeat_review.aligned(items)], [1, -1])

    def test_different_trace_ids_and_invalid_guard(self):
        cli = CliRunner()
        for options in [
            ["--trace", "a"],
            ["--trace", "0", "--trace", "1"],
            ["--spike-guard"],
        ]:
            r = cli.invoke(
                combine_spectra.main,
                ["-o", "out.fits", *options, "one.fits", "two.fits"],
            )
            self.assertEqual(r.exit_code, 2, r.output)

    def test_legacy_and_blocked_upload(self):
        with patch("builtins.input", return_value="") as prompt:
            for status in ("MIXED", "OUTSIDE"):
                with self.assertRaisesRegex(ValueError, "blocked"):
                    fritz_upload.verify_destination(
                        {"PLACEMENT": status}, "T", "spectrum"
                    )
            prompt.assert_not_called()
            with self.assertRaisesRegex(ValueError, "review"):
                fritz_upload.verify_destination({"OBJECT": "T"}, "T", "spectrum")
            prompt.assert_called_once()

    def test_coadd_replay_survives_review(self):
        from scripts import nightly_review, nightly_spectra

        with TemporaryDirectory() as d:
            root = Path(d)
            raw = root / "raw" / "2026-01-02"
            raw.mkdir(parents=True)
            h = fits.Header(
                dict(
                    FILENAME="AL001.fits",
                    IMAGECAT="SCIENCE",
                    OBS_MODE="SPECTROSCOPY",
                    OBJECT="T",
                    EXPTIME=100,
                )
            )
            h["DATE-OBS"] = "2026-01-02T21:00:00"
            fits.PrimaryHDU(header=h).writeto(raw / "AL001.fits")
            from jinja2 import Template

            with patch.object(
                nightly_spectra, "render", return_value=None
            ), patch.object(
                nightly_review, "review", return_value=({"exposures": {}}, {})
            ), patch.object(
                nightly_log,
                "products",
                return_value=[
                    dict(
                        path=root / "a.fits",
                        rejection={"state": "cycle"},
                        extension=1,
                        title="Coadd",
                        members=[],
                        placement_warning="",
                        target="T",
                    )
                ],
            ), patch.object(
                Template, "render", return_value=""
            ):
                p = nightly_log.build(raw.name, root)
                review = json.loads(p.with_name("report.json").read_text())[
                    "validation"
                ]
                self.assertIn("exposures", review)
                self.assertEqual(review["coadd_rejection"]["a.fits"]["state"], "cycle")


class AcquisitionControls(TestCase):
    def test_chart_and_tns_agreement_at_ra_wrap(self):
        from scripts import acquisition_catalogs as catalogues

        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            name = "ZTF25aauvber"
            chart = cache / "finding_charts.json"
            entry = dict(ra_deg=359.99999, dec_deg=1.0, source="Observer chart")
            chart.write_text(json.dumps({name: entry}))
            h = {"OBJECT": name}
            with patch.object(catalogues, "tns_position", side_effect=ValueError):
                self.assertEqual(
                    catalogues.references(h, cache, True, [])[2], "Finding chart"
                )
            (cache / (name + "_tns.json")).write_text("{}")
            with patch.object(
                catalogues, "tns_position", return_value=((0.00001, 1.0), "alias")
            ):
                self.assertEqual(catalogues.references(h, cache, True, [])[2], "TNS")
                chart.write_text(json.dumps({name: dict(entry, ra_deg=359.0)}))
                with self.assertRaisesRegex(ValueError, "disagree"):
                    catalogues.references(h, cache, True, [])

    def test_hook_slit_correction_requires_explicit_opt_in(self):
        from scripts import nightly_hook

        day = "2026-01-02"
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw" / day
            raw.mkdir(parents=True)
            for value, expected in [("", False), ("0", False), ("1", True)]:
                with patch.dict(
                    "os.environ", NOT_DRP_ABSOLUTE_SLIT_LOSS=value
                ), patch.object(nightly_log, "build") as build:
                    nightly_hook.refresh(
                        "Acquisition", dict(raw=raw, output=tmp), "raw", ""
                    )
                    self.assertEqual(
                        build.call_args.kwargs.get("absolute_slit_loss", False),
                        expected,
                    )
