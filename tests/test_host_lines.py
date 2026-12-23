"""Blind search, spatial localization, extraction masks and cached ALFOSC QA."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from astropy.io import fits
from astropy.table import Table
import numpy as np

from scripts.host_lines import alfosc, nightly, search, search_trace_lines
from scripts.host_lines.complex_fit import fit_complex
from scripts.host_lines.origin import analyze_origin


def detector(z=0.10, offset=0.0, names=None):
    """Tilted vacuum solution with a spatially common sky and resolved continuum."""
    x = np.arange(144) - 72.0
    w = np.arange(3890.0, 8655.0, 3.5)[:, None] + 0.025 * x
    sky = 90 + 100 * np.exp(-0.5 * ((w - 5578.89) / 7) ** 2)
    y = sky + 20 * np.exp(-0.5 * (x / 2.5) ** 2)
    spatial = np.exp(-0.5 * ((x - offset) / 2.3) ** 2)
    for name in search.GROUPS if names is None else names:
        for i, rest in enumerate(search.GROUPS[name][0]):
            amp = [5.0, 30.0, 15.0][i] if name == "Halpha_NII" else 20.0 + 5 * i
            y += spatial * amp * np.exp(-0.5 * ((w - rest * (1 + z)) / 7.0) ** 2)
    return dict(
        data=y,
        wave=w,
        ivar=np.ones_like(y),
        sky=sky,
        mask=np.zeros_like(y, dtype=int),
        trace=np.full(len(w), 72.0),
    )


class LineTests(unittest.TestCase):
    def test_blind_groups_and_native_spatial_checks(self):
        for offset, status in [(0, "trace_coincident"), (7, "offset_emission")]:
            a = detector(offset=offset)
            s, e, trials = search_trace_lines(a, 17.0)
            self.assertEqual(s["status"], "candidate")
            self.assertAlmostEqual(s["z"], 0.1, delta=0.00015)
            self.assertGreaterEqual(s["solutions"][0]["number_of_groups"], 3)
            self.assertTrue(s["spatial_validation"]["passed"])
            self.assertEqual(len(trials), 1)
            location, packets = analyze_origin(dict(spectral=s), a)
            self.assertEqual(location["status"], status)
            self.assertIsNone(location["accepted_redshift"])
            self.assertTrue(packets)
            for line in location["lines"]:
                self.assertEqual(len(line["trials"]), 8)

    def test_uniform_sky_and_noise(self):
        a = detector(names=[])
        a["data"] += np.random.default_rng(42).normal(size=a["data"].shape)
        s, e, trials = search_trace_lines(a, 17.0)
        self.assertIsNone(s["z"])
        self.assertEqual(len(trials), 2)
        self.assertTrue(np.allclose(e["wave_vacuum"], a["wave"][:, 72]))
        # A tilted, bright sky line leaves interpolation residuals. It must
        # stay visible in the diagnostic but never seed a redshift.
        delta = np.abs(e["counts"] - np.nanmedian(e["counts"])) / e["sigma"]
        sky = (e["wave_vacuum"] > 5560) & (e["wave_vacuum"] < 5600)
        self.assertGreater(np.nanmax(delta[sky]), 5)
        self.assertLess(np.nanmax(delta[~sky]), 5)

    def test_masked_aperture_cannot_supply_a_partial_sum(self):
        a = detector()
        a["mask"][500, 88] = 2
        e = search.extract_2d_line_spectrum(a)
        self.assertFalse(e["valid"][500])
        self.assertTrue(np.isnan(e["counts"][500]))
        self.assertTrue(search.sum_trace_aperture(e, 10)["valid"][500])

    def test_complex_is_one_group_and_cannot_establish_origin(self):
        a = detector(z=0.035, names=["Halpha_NII"])
        s, e, _ = search_trace_lines(a, 17.0)
        self.assertEqual(s["method"], "halpha_nii_complex")
        self.assertAlmostEqual(s["z"], 0.035, delta=0.0001)
        self.assertEqual(s["solutions"][0]["number_of_groups"], 1)
        self.assertEqual(
            analyze_origin(dict(spectral=s), a)[0]["status"], "insufficient_evidence"
        )
        error = e["sigma"].copy()
        error[abs(e["wave_vacuum"] - 6585.27 * 1.035) < 10] = np.nan
        with self.assertRaisesRegex(ValueError, "core"):
            fit_complex(e["wave_vacuum"], e["counts"], error, 0.035, 17.0)

    def test_single_emission_line_is_insufficient(self):
        a = detector(z=0.12, names=["Hbeta"])
        s, _, _ = search_trace_lines(a, 17.0)
        self.assertIsNone(s["z"])

    def test_ambiguous_search_never_triggers_fallback(self):
        with patch(
            "scripts.host_lines._search", return_value=dict(status="ambiguous", z=None)
        ) as run:
            s, _, _ = search_trace_lines(detector(), 17.0)
        self.assertEqual(s["status"], "ambiguous")
        run.assert_called_once()

    def test_extraction_only_mask_trial_never_promoted(self):
        a = detector(z=0.035, names=["Halpha_NII"])
        a["mask"][abs(a["wave"] - 6564.61 * 1.035) < 15] = 256
        a["mask"][100, 72] = 258
        with patch.object(
            alfosc,
            "detector",
            return_value=(a, dict(arc_fwhm_A=17.0, extract_bit=True)),
        ):
            record, samples = alfosc.measure(None, None, None)
        self.assertIsNone(record["spectral"]["z"])
        self.assertIsNone(record["accepted_redshift"])
        self.assertAlmostEqual(
            record["mask_trial"]["spectral"]["z"], 0.035, delta=0.0001
        )
        self.assertFalse(samples["trial_20_valid"][100])
        self.assertEqual(record["display"], "trial")
        self.assertEqual(a["mask"][100, 72], 258)

    def test_trace_selection(self):
        traces = dict(A=dict(used=[]), B=dict(used=[]))
        with self.assertRaises(ValueError):
            nightly.select_trace(dict(traces=traces))
        traces["B"]["used"].append("coadd")
        self.assertEqual(nightly.select_trace(dict(traces=traces)), "B")

    def test_alfosc_pair_velocity_and_cache_integrity(self):
        a = detector()
        trace = "SPAT0072-SLIT0250-DET01"
        h = fits.Header(
            dict(
                FILENAME="A.fits",
                TARGET="ZTF",
                MJD=60000.0,
                EXPTIME=900.0,
                PYP_SPEC="not_alfosc",
                BINNING="1,1",
                DISPNAME="Grism_4",
                DECKER="Slit_1.0",
            )
        )
        factor = 1.00009
        obj = fits.BinTableHDU(
            Table(
                dict(
                    TRACE_SPAT=a["trace"],
                    OPT_MASK=np.ones(len(a["trace"]), int),
                    OPT_WAVE=a["wave"][:, 72] * factor,
                )
            ),
            name=trace,
        )
        obj.header.update(DET="DET01", VEL_CORR=factor)
        two = fits.HDUList([fits.PrimaryHDU(header=h)])
        for k, name in zip(
            ["data", "sky", "ivar", "mask", "wave"],
            ["SCIIMG", "SKYMODEL", "IVARRAW", "BPMMASK", "WAVEIMG"],
        ):
            two.append(
                fits.ImageHDU(
                    a[k] * factor if k == "wave" else a[k], name="DET01-" + name
                )
            )
        two[1].header.update(VEL_CORR=factor, VEL_TYPE="heliocentric")
        two.append(
            fits.BinTableHDU(
                Table(
                    dict(
                        SpatOrderID=[250],
                        IDs_Wave_range=["3890 - 8655"],
                        measured_fwhm=[5.0],
                        dWave=[3.5],
                        RMS=[0.12],
                    )
                ),
                name="DET01-WAVESOL",
            )
        )
        two.append(
            fits.BinTableHDU(Table(dict(platescale=[0.2138])), name="DET01-DETECTOR")
        )
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, image = d / "spec.fits", d / "image.fits"
            fits.HDUList([fits.PrimaryHDU(header=h), obj]).writeto(spec)
            two.writeto(image)
            frame = dict(
                spec=spec,
                image=image,
                raw=d / "A.fits",
                target="ZTF",
                traces={trace: dict(used=[])},
                visit={"status": "OUTSIDE"},
            )

            def save(items, stem):
                for ext in (".jpg", ".pdf"):
                    stem.with_suffix(ext).write_bytes(b"figure")

            with patch.object(nightly.plots, "save", side_effect=save) as render:
                result, _ = nightly.exposure(frame, d, "test")
                self.assertEqual(result["placement"], "Outside slit")
                self.assertAlmostEqual(result["z"], 0.1, delta=0.00015)
                self.assertIsNone(result["accepted_redshift"])
                self.assertEqual(frame["lines"]["record"]["arc_fwhm_A"], 17.5)
                nightly.exposure(frame, d, "test")
                render.assert_called_once()
                Path(result["evidence"]).write_text("{}")
                with self.assertRaises((ValueError, KeyError)):
                    nightly.exposure(frame, d, "test")
            fits.setval(image, "MJD", value=60001.0)
            with self.assertRaisesRegex(ValueError, "Exposure mismatch"):
                alfosc.detector(spec, image, trace)
