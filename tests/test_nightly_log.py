"""Small offline night. Figures are opaque bytes, never replotted by the log."""

import base64
from contextlib import chdir
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from astropy.io import fits
from click.testing import CliRunner

from scripts import nightly_log as log
from scripts import create_datasets, nightly_hook, reduce_checked


class NightlyLog(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.day = "2026-01-31"
        self.raw = self.root / "raw" / self.day
        self.raw.mkdir(parents=True)
        self.path = self.raw / "AL001.fits"
        self.header = dict(
            FILENAME=self.path.name,
            OBJECT="ZTF26abcdefg",
            OBS_MODE="SPECTROSCOPY",
            IMAGETYP="OBJECT",
            IMAGECAT="SCIENCE",
            ALGRNM="Grism_#4",
            ALAPRTNM="Slit_1.0",
            EXPTIME=900.0,
            OBSERVER="<observer>",
        )
        self.header["DATE-OBS"] = "2026-02-01T01:00:00"
        fits.PrimaryHDU(header=fits.Header(self.header)).writeto(self.path)
        self.run = self.root / "QA" / "acquisition" / self.day / "run-1"
        self.run.mkdir(parents=True)
        self.stem = "ZTF26abcdefg_AL000"
        self.row = dict(
            science=self.path.name,
            target=self.header["OBJECT"],
            slit="AL000.fits",
            stem=self.stem,
            status="OUTSIDE",
            width_as=1.0,
            cross_as=-2.0,
            warnings="",
        )
        self.report = dict(
            raw=str(self.raw.resolve()),
            inputs=[
                [self.path.name, self.path.stat().st_size, self.path.stat().st_mtime_ns]
            ],
            rows=[self.row],
        )
        self.save()

    def save(self):
        (self.run / "report.json").write_text(json.dumps(self.report))

    def checked(self, *flags, target="science", error=None):
        dataset = self.root / f"{self.day}-{target}.pypeit"
        dataset.touch()
        with chdir(self.root), patch.object(
            reduce_checked, "run_dataset", side_effect=error
        ), patch.object(reduce_checked, "check_dataset", return_value={}):
            return CliRunner().invoke(
                reduce_checked.main,
                [str(dataset), "--spat", "249", "--no-acquisition", *flags],
            )

    @patch.object(nightly_hook, "local_desktop", return_value=True)
    @patch.object(log, "open_report")
    def test_preparation_then_checked_opens_once_and_keeps_refreshing(self, show, desktop):
        with chdir(self.root), patch.object(create_datasets, "produce_dataset"):
            result = CliRunner().invoke(create_datasets.main, [self.day, "--no-acquisition"])
        self.assertEqual(result.exit_code, 0, result.output)
        page = self.root.resolve() / "QA" / "nightly" / self.day / "index.html"
        show.assert_called_once_with(page)
        self.assertIn("Dataset preparation", page.read_text())
        result = self.checked()
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("Checked extraction", page.read_text())
        show.assert_called_once_with(page)
        self.assertEqual(self.checked("--open-log").exit_code, 0)
        self.assertEqual(show.call_count, 2)

    @patch.object(nightly_hook, "local_desktop", return_value=True)
    @patch.object(log, "open_report")
    def test_checked_skips_and_retries_browser_failures(self, show, desktop):
        self.assertEqual(self.checked("--check-only", "--open-log").exit_code, 0)
        self.assertFalse((self.root / "QA" / "nightly").exists())
        self.assertEqual(self.checked(target="STD-test").exit_code, 0)
        self.assertEqual(self.checked("--no-open-log").exit_code, 0)
        self.assertNotEqual(self.checked(error=ValueError("bad trace")).exit_code, 0)
        show.assert_not_called()
        show.side_effect = [OSError("browser unavailable"), None]
        result = self.checked()
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("browser unavailable", result.output)
        self.assertEqual(self.checked().exit_code, 0)
        self.assertEqual(self.checked().exit_code, 0)
        self.assertEqual(show.call_count, 2)

    @patch.object(log, "open_report")
    def test_remote_requires_explicit_open(self, show):
        with patch.dict("os.environ", {"SSH_CONNECTION": "remote"}):
            self.assertEqual(self.checked().exit_code, 0)
            show.assert_not_called()
            self.assertEqual(self.checked("--open-log").exit_code, 0)
            show.assert_called_once()

    @patch.object(log, "open_report")
    def test_reopen_archived_page_without_raw_or_rebuild(self, show):
        page = log.build(self.day, self.root)
        self.raw.rename(self.root / "archived")
        args = [self.day, "--root", str(self.root), "--open-only"]
        with patch.object(log, "build", side_effect=AssertionError):
            result = CliRunner().invoke(log.main, args)
            self.assertEqual(result.exit_code, 0, result.output)
            show.assert_called_once_with(page)
            page.unlink()
            result = CliRunner().invoke(log.main, args)
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn("No saved nightly log", result.output)
            show.assert_called_once()

    def test_exact_images_and_post_midnight_science(self):
        for stem in (self.stem + "_acquisition", "SlitPlacement_" + self.day):
            for ext in (".jpg", ".pdf"):
                (self.run / (stem + ext)).write_bytes(
                    (stem + ext).encode() + b"\xff\x00"
                )
        with patch("requests.get", side_effect=AssertionError), patch(
            "scripts.acquisition.generate", side_effect=AssertionError
        ):
            page = log.build(self.day, self.root)
        html = page.read_text()
        self.assertIn("Outside the slit", html)
        self.assertIn("2026-02-01 01:00:00", html)
        self.assertIn("No extraction", html)
        self.assertIn("&lt;observer&gt;", html)
        manifest = json.loads(page.with_name("report.json").read_text())
        self.assertEqual(len(manifest["sha256"]), 4)
        for link, digest in manifest["sha256"].items():
            data = (page.parent / link).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            self.assertIn(base64.b64encode(data).decode(), html)

    def test_theme_controls_are_separate_from_report_views(self):
        html = log.build(self.day, self.root).read_text()
        self.assertIn('role="radiogroup" aria-label="Report theme"', html)
        choices = re.findall(r'<input type="radio" name="theme" value="(\w+)"( checked)?>', html)
        self.assertEqual(choices, [("pearl", " checked"), ("eclipse", ""), ("jade", "")])
        for theme, _ in choices[1:]:
            self.assertIn(f':root[data-theme="{theme}"]', html)
        self.assertNotIn('name="halo"', html)
        self.assertNotIn('data-halo', html)
        self.assertNotIn('NOT_DRP.halo', html)
        self.assertIn('data-mode="all" aria-pressed="true"', html)
        self.assertIn('<select aria-label="Jump to target">', html)

    def test_compact_log_keeps_warnings_visible_and_explanations_collapsed(self):
        self.row["warnings"] = "Registration needs a manual check"
        (self.run / f"SlitPlacement_{self.day}.jpg").write_bytes(b"collage")
        self.save()
        html = log.build(self.day, self.root).read_text()
        self.assertNotRegex(html, r"<details\b[^>]*\bopen\b")
        # This small night has no nested FITS history or calibration details.
        visible = re.sub(r"</summary>.*?</details>", "", html, flags=re.S)
        for label in (
            "Outside the slit",
            "-2.00",
            "Outside slit",
            "How to read the QC flags",
            "Astrometry and files",
        ):
            self.assertIn(label, visible)
        for note in (
            self.row["warnings"],
            "Positive offsets follow",
            "12–24 pixels",
            "measured minus reference",
        ):
            self.assertIn(note, html)
            self.assertNotIn(note, visible)
        self.assertNotIn("Identity unverified", html)
        self.assertNotIn("Verify source identity", html)
        # A miss is the sole summary, even when other diagnostics are available.
        table = html.split('id="exposure-review"', 1)[1].split("</section>", 1)[0]
        self.assertIn('class="warn">Outside slit</td>', table)
        self.assertIn('class="warn">Outside slit</summary>', html)
        self.assertIn("Missing spec2d", html)
        self.assertNotIn("Missing spec2d", visible)

    def test_placement_warning_distinguishes_mixed_and_missing_visits(self):
        def frame(status):
            return dict(role="Science", visit=dict(status=status) if status else None)

        outside = frame("OUTSIDE")
        inside = frame("INSIDE")
        self.assertEqual(log.placement_warning([outside, outside]), "Outside slit")
        self.assertEqual(log.placement_warning([outside, inside]), "Some exposures outside slit")
        self.assertEqual(log.placement_warning([inside, frame(None)]), "Check slit placement")
        self.assertEqual(log.placement_warning([frame("REVIEW")]), "Check slit placement")
        self.assertEqual(log.placement_warning([inside]), "")
        self.assertEqual(log.placement_warning([dict(role="Standard", visit=None)]), "")

    def test_no_stale_success_and_no_cross_target_binding(self):
        self.row["target"] = "Other"
        self.save()
        self.assertIn("withheld", log.build(self.day, self.root).read_text())
        self.row["target"] = self.header["OBJECT"]
        self.save()
        self.assertIn("Outside the slit", log.build(self.day, self.root).read_text())
        (self.run.parent / "run-2").mkdir()
        (self.run.parent / "run-2" / "report.json").write_text("invalid")
        html = log.build(self.day, self.root).read_text()
        self.assertIn("withheld", html)
        self.assertNotIn("Outside the slit", html)

    def test_changed_figure_withheld(self):
        image = self.run / (self.stem + "_acquisition.jpg")
        image.write_bytes(b"changed")
        self.report["figure_sha256"] = {
            image.name: hashlib.sha256(b"original").hexdigest()
        }
        self.save()
        html = log.build(self.day, self.root).read_text()
        self.assertIn("saved figure changed", html)
        self.assertNotIn("Outside the slit", html)

    def test_missing_and_stale_products_are_visible(self):
        scidir = self.root / "sci" / (self.day + "-target")
        scidir.mkdir(parents=True)
        h = fits.Header(
            dict(FILENAME=self.path.name, TARGET="Wrong", PYP_SPEC="not_alfosc")
        )
        fits.PrimaryHDU(header=h).writeto(scidir / "spec1d_wrong.fits")
        page = log.build(self.day, self.root)
        html = page.read_text()
        self.assertIn("spec1d_wrong.fits withheld", html)
        self.assertIn("no saved acquisition JPG", html)
        self.assertNotIn('src="data:', html)

    def test_coadd_verifies_each_member(self):
        path = self.root / "coadd.fits"
        primary = fits.PrimaryHDU(
            header=fits.Header(
                dict(
                    FILENAME=self.path.name,
                    TARGET=self.row["target"],
                    PYP_SPEC="not_alfosc",
                    DECKER="Slit_1.0",
                    DISPNAME="Grism_4",
                )
            )
        )
        primary.header["DATE-OBS"] = self.header["DATE-OBS"]
        primary.header.add_history("PypeIt Coadded 1 objects from 1 spec1d files")
        primary.header.add_history('From "spec1d_A.fits"')
        trace = "SPAT0248-SLIT0250-DET01"
        primary.header.add_history(trace)
        table = fits.BinTableHDU()
        table.header["DMODCLS"] = "OneSpec"
        fits.HDUList([primary, table]).writeto(path)
        frames, _, _ = log.inventory(self.raw, [])
        f = frames[self.path.name]
        f["spec"] = Path("spec1d_A.fits")
        issues = []
        self.assertFalse(log.products(self.root, frames, issues, []))
        self.assertIn("withheld", issues[0])
        f["traces"][trace] = {"used": []}
        self.assertEqual(
            log.products(self.root, frames, [], [])[0]["members"],
            [(self.path.name, trace)],
        )
        self.assertEqual(f["traces"][trace]["used"], ["coadd.fits"])
        fits.setval(path, "QAONLY", value=True)
        self.assertFalse(log.products(self.root, frames, [], []))
        self.assertEqual(f["traces"][trace]["used"], ["coadd.fits"])

    def test_failed_stage_preserves_exception_and_records_outcome(self):
        @nightly_hook.logged("Test extraction", "day")
        def fail(day):
            raise ValueError("Trace not found")

        with patch.object(Path, "cwd", return_value=self.root):
            with self.assertRaisesRegex(ValueError, "Trace not found"):
                fail(day=self.day)
        page = self.root / "QA" / "nightly" / self.day / "index.html"
        self.assertIn("Trace not found", page.read_text())
        result = CliRunner().invoke(log.main, [self.day, "--root", str(self.root)])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("Trace not found", page.read_text())
