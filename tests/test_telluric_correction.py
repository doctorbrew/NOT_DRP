"""Small OneSpec fixtures exercise the real validation without a PCA grid."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import click
from click.testing import CliRunner
import numpy as np
from astropy.io import fits
from astropy.table import Table

from scripts import convert_spec1d, nightly_telluric, telluric_correction as tel


class TelluricTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name).resolve() / "combine.fits"
        self.wave = w = np.arange(5500.0, 9250.0, 3.0)
        self.transmission = np.ones_like(w)
        for _, lo, hi in tel.BANDS:
            self.transmission[(w >= lo) & (w <= hi)] = 0.7
        first = fits.PrimaryHDU()
        first.header.update(
            PYP_SPEC="not_alfosc",
            TARGET="Test",
            MJD=60400.0,
            DISPNAME="Grism_4",
            DECKER="Slit_1.0",
        )
        for line in [
            "PypeIt Coadded 1 objects from 1 spec1d files",
            'From "spec1d_A.fits"',
            "SPAT0248-SLIT0250-DET01",
        ]:
            first.header.add_history(line)
        data = fits.BinTableHDU(
            Table(
                dict(
                    wave=w,
                    flux=10 * self.transmission,
                    ivar=np.full_like(w, 4),
                    mask=np.ones(len(w), dtype=int),
                )
            )
        )
        data.header.update(DMODCLS="OneSpec", FLUXED=True)
        fits.HDUList([first, data]).writeto(self.parent)
        self.transmission[(w < 6000) | (w > 9000)] = 0.02
        self.success = True
        self.log = (
            "maxiter=3 reached in robust_optimize\nFitting object + telluric model\n"
        )

    def engine(self, args, cwd, stdout, **kwargs):
        self.assertEqual(args[0], "pypeit_tellfit")
        self.assertEqual(Path(args[1]), self.parent)
        paths = tel.files(self.parent, cwd)
        stdout.write(self.log)
        paths["parameters"].write_text(
            "fit_wv_min_max = 6000., 9000.,\nteltype = pca\nobjmodel = poly\npolyorder = 3\nmaxiter = 6\n"
        )
        t = self.transmission
        with fits.open(self.parent) as hd:
            data = Table(hd[1].data)
            data["flux"] /= t
            data["ivar"] *= t**2
            data["telluric"] = t
            data["sigma"] = 1 / np.sqrt(data["ivar"])
            data["obj_model"] = 10.0
            hd[1] = fits.BinTableHDU(data, header=hd[1].header)
            hd.writeto(paths["corrected"])
        model = Table(
            dict(
                WAVE=[self.wave],
                TELLURIC=[t],
                SUCCESS=[self.success],
                TELL_RESLN=[500.0],
            )
        )
        fits.BinTableHDU(model, name="MODEL").writeto(paths["model"])

    def fit(self):
        with patch.object(tel.subprocess, "run", side_effect=self.engine), patch.object(
            tel, "version", return_value="3.0"
        ):
            return tel.fit(self.parent)

    def test_bounded_correction_and_variance(self):
        before = tel.digest(self.parent)
        record = self.fit()
        self.assertEqual(record["parent_sha256"], before)
        self.assertEqual(tel.digest(self.parent), before)
        self.assertEqual(record["qc"]["flags"], [])
        self.assertTrue(record["qc"]["initial_limit"])
        for band in record["qc"]["bands"]:
            np.testing.assert_allclose(band["residuals"], [0.3, 0])
        path = tel.export_product(self.parent)
        with fits.open(path) as hd:
            child = hd[1].data
            np.testing.assert_allclose(child["flux"], 10)
            np.testing.assert_allclose(child["ivar"], 4 * child["telluric"] ** 2)
            np.testing.assert_allclose(child["sigma"], 0.5 / child["telluric"])
            np.testing.assert_allclose(child["telluric"][self.wave < 6000], 1)
            np.testing.assert_allclose(child["telluric"][self.wave > 9000], 1)
        with self.assertRaisesRegex(ValueError, "uncorrected"):
            tel.fit(path)

    def test_refit_cli_sets_local_rejection_limit(self):
        before = tel.digest(tel.CONFIG)
        with patch.object(tel.subprocess, "run", side_effect=self.engine), patch.object(
            tel, "version", return_value="3.0"
        ):
            result = CliRunner().invoke(tel.main, [str(self.parent), "--maxiter", "9"])
        self.assertEqual(result.exit_code, 0, result.output)
        _, paths, _ = tel.load(self.parent)
        self.assertIn("maxiter = 9", paths["config"].read_text())
        self.assertEqual(tel.digest(tel.CONFIG), before)

    def test_ascii_export_uses_verified_fit_and_separate_directory(self):
        record = self.fit()
        before = tel.digest(self.parent)
        corrected = tel.export_product(self.parent)
        args = [str(self.parent), "params.pypeit", "--telluric", "--no-plot"]
        with patch.object(
            convert_spec1d, "create_header", return_value={"OBJECT": "Test"}
        ) as header:
            result = CliRunner().invoke(convert_spec1d.main, args)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(header.call_args.args[3:], (corrected, None, str(self.parent)))
        exports = list(nightly_telluric.verified_exports(corrected, "Test", record))
        self.assertEqual(len(exports), 5)
        self.assertEqual(list(self.parent.parent.glob("*.ascii")), [])
        self.assertEqual(tel.digest(self.parent), before)
        table = np.loadtxt(exports[-1])
        np.testing.assert_allclose(table[:, 0], self.wave)
        np.testing.assert_allclose(table[:, 1], 10.0)
        np.testing.assert_allclose(
            table[:, 2], 0.5 / fits.getdata(corrected)["telluric"]
        )
        raw = corrected.with_name("pypeit_raw.fits")
        result = CliRunner().invoke(
            convert_spec1d.main,
            [
                str(raw),
                "params.pypeit",
                "--coadd-parent",
                str(self.parent),
                "--no-plot",
            ],
        )
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("current bounded", result.output)

    def test_tampering_and_stale_parent_block_export(self):
        self.fit()
        product = tel.export_product(self.parent)
        with fits.open(product, mode="update") as hd:
            hd[1].data["ivar"][500] *= 2
        with self.assertRaisesRegex(click.ClickException, "Changed telluric corrected"):
            tel.export_product(self.parent)
        with fits.open(self.parent, mode="update") as hd:
            hd[1].data["flux"][500] += 1
        with self.assertRaisesRegex(click.ClickException, "Stale"):
            tel.export_product(self.parent)

    def test_failed_refit_does_not_fall_back(self):
        self.fit()
        product = tel.export_product(self.parent)
        with patch.object(
            tel.subprocess,
            "run",
            side_effect=subprocess.CalledProcessError(1, "tellfit"),
        ), patch.object(tel, "version", return_value="3.0"):
            with self.assertRaises(subprocess.CalledProcessError):
                tel.fit(self.parent)
        self.assertTrue(product.is_file())
        with self.assertRaisesRegex(click.ClickException, "fit failed"):
            tel.export_product(self.parent)

    def test_flags_block_export(self):
        self.transmission[(self.wave >= 7580) & (self.wave <= 7710)] = 0.2
        self.success = False
        self.log += "maxiter=6 reached in robust_optimize"
        flags = self.fit()["qc"]["flags"]
        for flag in [
            "Extreme transmission",
            "Optimizer did not converge",
            "Rejection iteration limit",
            "O2 A 7580–7710 Å residual",
        ]:
            self.assertIn(flag, flags)
        with self.assertRaisesRegex(click.ClickException, "withheld"):
            tel.export_product(self.parent)

    def test_missing_band_or_continuum(self):
        for valid, flux in [
            (self.wave < 7650, np.ones_like(self.wave)),
            (self.wave > 0, -np.ones_like(self.wave)),
        ]:
            self.assertIsNone(tel.band_check(self.wave, flux, flux, valid, 7580, 7710))

    def test_placement_required_for_every_member(self):
        frames = {
            "A": {"visit": {"status": "INSIDE"}},
            "B": {"visit": {"status": "OUTSIDE"}},
        }
        with patch(
            "scripts.nightly_log.inventory", return_value=(frames, [], [])
        ), patch("scripts.nightly_log.acquisition"):
            tel.check_placement(self.parent.parent, ["A"])
            for name in ("B", "missing"):
                with self.assertRaisesRegex(click.ClickException, "in-slit"):
                    tel.check_placement(self.parent.parent, ["A", name])

    def test_offline_review_links_only_matching_exports(self):
        record = self.fit()
        path = tel.export_product(self.parent)
        good = path.with_name(path.stem + "_4000.ascii")
        good.write_text(
            f"# OBJECT=Test\n# TEL_SHA256={tel.digest(path)}\n# PARENT_SHA256={tel.digest(self.parent)}\n"
        )
        path.with_name(path.stem + "_3000.ascii").write_text("# OBJECT=Test\n")
        panel = dict(
            path=self.parent,
            extension=1,
            target="Test",
            title="Test",
            placement_warning="",
        )
        issues = []
        with patch.object(
            nightly_telluric, "save", return_value=Path("plot")
        ), patch.object(tel.subprocess, "run") as process:
            reports, _ = nightly_telluric.diagnostics(
                [panel], "2026-12-19", self.parent.parent, issues
            )
            self.assertEqual(issues, [])
            self.assertEqual(reports[str(self.parent)]["qc"], record["qc"])
            self.assertTrue(reports[str(self.parent)]["export_allowed"])
            self.assertEqual(panel["tell"]["exports"], [good])
            panel["placement_warning"] = "Outside slit"
            reports, _ = nightly_telluric.diagnostics(
                [panel], "2026-12-19", self.parent.parent, issues
            )
            self.assertFalse(reports[str(self.parent)]["export_allowed"])
            self.assertEqual(panel["tell"]["exports"], [])
            process.assert_not_called()
