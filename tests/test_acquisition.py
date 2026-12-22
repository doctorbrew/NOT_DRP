"""Small synthetic ALFOSC night. No network, PypeIt run or TeX required."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from click.testing import CliRunner

from scripts import acquisition as qa, acquisition_catalogs as catalogs, reduce_checked


class Acquisition(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "2025-01-02"
        self.raw.mkdir()
        self.op = dict(
            FILENAME="AL001.fits",
            OBJECT="ALFOSC target acquisition",
            DETXBIN=1,
            DETYBIN=1,
            DETWIN1="[601:1000,501:900]",
            ALAPRTNM="Open",
            ALGRNM="Open_(Lyot)",
            IMAGECAT="ACQUISITION",
            OBS_MODE="IMAGING",
            TCSTGT="ZTF25abcdefg",
            GROUPID="test",
            RA=120.0,
            DEC=2.0,
            OBJRA=8.0,
            OBJDEC=2.0,
            FIELD=10.0,
            EXPTIME=10.0,
        )
        self.op["DATE-OBS"] = "2025-01-02T23:59:00"
        self.sl = dict(
            self.op, FILENAME="AL002.fits", ALAPRTNM="Slit_1.0", ALAPRORI="Horizontal"
        )
        self.sl["DATE-OBS"] = "2025-01-02T23:59:50"
        self.sc = dict(
            self.sl,
            FILENAME="AL003.fits",
            IMAGECAT="SCIENCE",
            OBS_MODE="SPECTROSCOPY",
            OBJECT=self.op["TCSTGT"],
            ALGRNM="Grism_#4",
        )
        self.sc["DATE-OBS"] = "2025-01-03T00:01:00"

    def test_visit_requires_last_compatible_pair(self):
        self.assertEqual(
            qa.match(self.sc, [self.op, self.sl]), (self.op, self.sl, None)
        )
        for key, bad in [
            ("GROUPID", "other"),
            ("TCSTGT", "other"),
            ("RA", 120.1),
            ("ALAPRTNM", "Slit_1.3"),
            ("FIELD", 11),
            ("DETXBIN", 2),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                qa.match(self.sc, [self.op, self.sl, dict(self.sl, **{key: bad})])
        with self.assertRaises(ValueError):
            qa.match(self.sc, [self.op, self.sl, self.op])

    def test_missing_and_copied_frames(self):
        for h in (self.sc, self.sl):
            fits.PrimaryHDU(header=fits.Header(h)).writeto(self.raw / h["FILENAME"])
        fits.PrimaryHDU(header=fits.Header(self.op)).writeto(self.raw / "Aderived.fits")
        with patch.object(catalogs.requests, "get") as net:
            out, rows = qa.generate(self.raw, self.root / "out")
            net.assert_not_called()
        self.assertEqual(rows[0]["status"], "UNAVAILABLE")
        self.assertIn("AL003.fits", (out / "measurements.csv").read_text())
        self.assertFalse(list(out.glob("*.jpg")))

    def test_offline_tcs_hours_not_offset_pointing(self):
        with patch.object(catalogs.requests, "get") as net:
            origin, _, label, pts, stars, template = catalogs.references(
                dict(self.sc, RA=120.05), self.root, True, []
            )
            net.assert_not_called()
        self.assertEqual(
            (origin, label, len(pts), stars, template),
            ((120.0, 2.0), "TCS", 0, None, None),
        )

    def fink_row(self, **fields):
        row = dict(
            objectId=self.sc["OBJECT"],
            candid=3637502412815015004,
            fid=1,
            jd=2461392.0,
            magpsf=19.2,
            sigmapsf=0.1,
            ra=120.0,
            dec=2.0,
            programid=1,
            isdiffpos="t",
        )
        return {"i:" + k: v for k, v in dict(row, **fields).items()}

    def test_public_detections_and_offline_replay(self):
        target = self.sc["OBJECT"]
        good = self.fink_row()
        rows = [good, good, self.fink_row(fid=2, candid=45, isdiffpos=1)]
        rows += [
            self.fink_row(candid=46, **bad)
            for bad in [
                dict(programid=2),
                dict(isdiffpos="f"),
                dict(magpsf=None),
                dict(sigmapsf=0),
                dict(ra=None),
                dict(dec=91),
                dict(fid=7),
                dict(ra=np.nan),
            ]
        ]
        rows.append(dict(self.fink_row(candid=47), **{"d:tag": "upperlim"}))
        with patch.object(catalogs.requests, "post") as post:
            post.return_value.json.return_value = rows
            snap = catalogs.fink_snapshot(target, self.root, False)
            self.assertEqual(post.call_args.args[0], catalogs.FINK_URL)
            self.assertNotIn("headers", post.call_args.kwargs)
            self.assertEqual([r["filter"] for r in snap["data"]], ["ztfg", "ztfr"])
            self.assertEqual(snap["data"][0]["mjd"], 61391.5)
            self.assertEqual(snap["data"][0]["candid"], str(good["i:candid"]))
            self.assertEqual(catalogs.fink_snapshot(target, self.root), snap)
            self.assertEqual(post.call_count, 1)
            for bad in [
                [],
                [self.fink_row(objectId="ZTF25zzzzzzz")],
                [good, self.fink_row(dec=1)],
            ]:
                post.return_value.json.return_value = bad
                with self.assertRaises(ValueError):
                    catalogs.fink_snapshot(target, self.root, False, refresh=True)
                self.assertEqual(catalogs.fink_snapshot(target, self.root), snap)

    def test_tns_exact_alias_and_separate_fink_median(self):
        target = self.sc["OBJECT"]
        obj = dict(
            objname="2025abc",
            name_prefix="SN",
            radeg=120.0001,
            decdeg=2.0,
            internal_names="ATLAS25xyz, " + target,
        )
        with patch.dict(
            "os.environ", TNS_BOT_ID="42", TNS_BOT_NAME="test", TNS_API_KEY="dummy"
        ), patch.object(catalogs.requests, "post") as post:
            post.return_value.json.side_effect = [
                {"data": [dict(objname="2025abc")]},
                {"data": dict(obj, internal_names=target + "x")},
                {"data": {"reply": [dict(objname="2025abc")]}},
                {"data": {"reply": obj}},
                [self.fink_row(), self.fink_row(candid=34, ra=120.00002)],
            ]
            with self.assertRaisesRegex(ValueError, "mismatch"):
                catalogs.tns_position(target, self.root, False)
            catalogs.tns_position(target, self.root, False)
            catalogs.fink_snapshot(target, self.root, False)
            origin, alias, label, pts, *_ = catalogs.references(
                self.sc, self.root, True, []
            )
            self.assertEqual(
                (origin, label, alias), ((120.0001, 2.0), "TNS", "SN 2025abc")
            )
            self.assertAlmostEqual(np.median(pts[:, 0]), 120.00001)
            self.assertEqual(post.call_count, 5)
            for path in self.root.glob("*.json"):
                self.assertNotIn("dummy", path.read_text())

    def test_legacy_fritz_caches_are_never_positions(self):
        target = self.sc["OBJECT"]
        (self.root / f"{target}.json").write_text('[1,2,"old"]')
        (self.root / f"{target}_ztf.json").write_text("[[1,2]]")
        with patch.object(catalogs.requests, "post") as post:
            origin, _, label, pts, *_ = catalogs.references(
                self.sc, self.root, True, []
            )
            post.assert_not_called()
        self.assertEqual((origin, label, len(pts)), ((120.0, 2.0), "TCS", 0))

    def night(self):
        # The catalogue is displaced from the header WCS. Recover both the
        # window origin and this displacement without using the target.
        d = 0.214 / 3600
        hdr = fits.Header(
            dict(
                CTYPE1="RA---TAN",
                CTYPE2="DEC--TAN",
                CRPIX1=801.0,
                CRPIX2=701.0,
                CRVAL1=120.0,
                CRVAL2=2.0,
                CD1_1=-d,
                CD1_2=0.0,
                CD2_1=0.0,
                CD2_2=d,
            )
        )
        xy = np.array(
            [
                (70, 80),
                (180, 70),
                (305, 87),
                (95, 180),
                (330, 210),
                (61, 311),
                (198, 304),
                (321, 320),
            ]
        )
        y, x = np.mgrid[:400, :400]
        image = np.zeros_like(x, float)
        for u, v in np.vstack([xy, [200, 200]]):
            image += 1000 * np.exp(-((x - u) ** 2 + (y - v) ** 2) / 12.0)
        slit = (abs(y - 200) <= 2) * (image + 250)
        for h, data in [(self.op, image), (self.sl, slit)]:
            fits.HDUList(
                [
                    fits.PrimaryHDU(header=fits.Header(h)),
                    fits.ImageHDU(data, header=hdr),
                ]
            ).writeto(self.raw / h["FILENAME"])
        fits.PrimaryHDU(header=fits.Header(self.sc)).writeto(
            self.raw / self.sc["FILENAME"]
        )
        w = WCS(hdr)
        w.wcs.crpix -= [595, 503]
        ra, dec = w.all_pix2world(xy, 0).T
        stars = Table(
            dict(ra=ra, dec=dec, pmra=np.zeros(len(ra)), pmdec=np.zeros(len(ra)))
        )
        return w, stars

    def test_registration_sign_slit_decision_and_reuse(self):
        w, stars = self.night()
        for dy, status in [(0, "INSIDE"), (-9, "OUTSIDE"), (2, "REVIEW")]:
            origin = w.all_pix2world([[200, 200 + dy]], 0)
            refs = (origin[0], "", "TNS", origin.copy(), stars, None)
            with patch.object(qa, "references", return_value=refs), patch.object(
                qa.geom, "direct_shift", return_value=np.zeros(2)
            ), patch("scripts.acquisition_plot.draw") as draw:
                out, rows = qa.generate(self.raw, self.root / "out")
                self.assertEqual(draw.call_count, 2, rows)
                self.assertEqual(rows[0]["status"], status, rows)
                self.assertAlmostEqual(rows[0]["cross_as"], dy * 0.214, places=3)
                self.assertEqual(rows[0]["gaia_n"], 8)
                self.assertIn(
                    "point(201.000,", next(out.glob("*_open.reg")).read_text()
                )
                self.assertEqual(
                    qa.generate(self.raw, self.root / "out", reuse=True)[0], out
                )
                self.assertEqual(draw.call_count, 2)
                self.assertEqual(
                    json.loads((out / "report.json").read_text())["rows"], rows
                )

    def test_changed_snapshot_or_legacy_report_forces_new_acquisition(self):
        w, stars = self.night()
        coords = w.all_pix2world([[200, 200], [201, 200]], 0)
        refs = (coords[0], "", "TNS", coords, stars, None)
        root = self.root / "out"
        with patch.object(qa, "references", return_value=refs), patch.object(
            qa.geom, "direct_shift", return_value=np.zeros(2)
        ), patch("scripts.acquisition_plot.draw"):
            old, _ = qa.generate(self.raw, root)
            path = old / "report.json"
            report = json.loads(path.read_text())
            report.pop("reference_policy")
            path.write_text(json.dumps(report))
            current, _ = qa.generate(self.raw, root, reuse=True)
            self.assertNotEqual(old, current)
            snapshot = catalogs.fink_path(old.parent / "cache", self.sc["OBJECT"])
            snapshot.write_text('{"revision":1}')
            fresh, _ = qa.generate(self.raw, root, reuse=True)
            self.assertNotEqual(fresh, current)
            snapshot.write_text('{"revision":2}')
            latest, _ = qa.generate(self.raw, root, reuse=True)
            self.assertNotEqual(fresh, latest)
            self.assertEqual((fresh / snapshot.name).read_text(), '{"revision":1}')

    def test_conflicting_positions_need_review(self):
        w, stars = self.night()
        positions = w.all_pix2world([[200, 200], [200, 190]], 0)
        refs = (positions[0], "", "TNS", positions[1:], stars, None)
        with patch.object(qa, "references", return_value=refs), patch.object(
            qa.geom, "direct_shift", return_value=np.zeros(2)
        ), patch("scripts.acquisition_plot.draw"):
            _, rows = qa.generate(self.raw, self.root / "out")
            self.assertEqual(rows[0]["status"], "REVIEW")
            self.assertIn("disagree", rows[0]["warnings"])

    def test_reacquisition_splits_visits_and_groups_exposures(self):
        for i, original in enumerate(
            [self.op, self.sl, self.sc, self.sc, self.op, self.sl, self.sc]
        ):
            h = dict(original, FILENAME=f"AL{i}.fits")
            h["DATE-OBS"] = f"2025-01-03T00:0{i}:00"
            fits.PrimaryHDU(header=fits.Header(h)).writeto(self.raw / h["FILENAME"])
        visits = list(qa.visits(self.raw))
        self.assertEqual([len(frames) for _, frames, _ in visits], [2, 1])
        self.assertEqual(
            [pair[1]["FILENAME"] for pair, _, _ in visits], ["AL1.fits", "AL5.fits"]
        )

    def test_no_gaia_has_no_sky_markers(self):
        self.night()
        with patch.object(catalogs.requests, "get") as net, patch(
            "scripts.acquisition_plot.draw"
        ) as draw:
            out, rows = qa.generate(self.raw, self.root / "out", offline=True)
            net.assert_not_called()
            self.assertEqual(rows[0]["status"], "UNREGISTERED")
            self.assertEqual(draw.call_count, 2)
            self.assertFalse(list(out.glob("*.reg")))
            self.assertNotIn("cross_as", rows[0])

    def test_nonblocking_hook_and_check_only(self):
        runner = CliRunner()
        with runner.isolated_filesystem(), patch.object(
            qa, "generate", side_effect=RuntimeError("network")
        ), patch.object(reduce_checked, "run_dataset") as run, patch.object(
            reduce_checked, "check_dataset", return_value={}
        ):
            Path("d.pypeit").write_text("data read\n path raw/2025-01-02\ndata end\n")
            for flags in [[], ["--no-acquisition"], ["--check-only"]]:
                result = runner.invoke(
                    reduce_checked.main, ["d.pypeit", "--spat", "200", *flags]
                )
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual("QA unavailable" in result.output, not flags)
            self.assertEqual(run.call_count, 2)
