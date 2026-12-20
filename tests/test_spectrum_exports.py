"""Synthetic setup and ASCII-export regressions; no plots or observing data."""
import ast
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import numpy as np
from astropy import table
from astropy.table import Table, MaskedColumn

ROOT = Path(__file__).resolve().parents[1]


def load_function(filename, name):
    # Avoid importing the plotting defaults or executing CLI entry points.
    tree = ast.parse((ROOT / 'scripts' / filename).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    namespace = {'np': np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), namespace)
    return namespace[name]


class SpectrumTests(unittest.TestCase):
    def test_ascii_export_writes_prepared_uncertainties(self):
        main = load_function('convert_spec1d.py', 'main')
        prepare = load_function('convert_spec1d.py', 'prepare_spectrum')
        spectrum = Table({'wave': [6000., 5000.], 'flux': [2., 1.], 'ivar': [4., 16.]})
        main.__globals__.update(table=table, os=os, plt=MagicMock(),
                                read_spectrum=lambda *args: (spectrum, None),
                                create_header=lambda *args: {}, prepare_spectrum=prepare)
        # Exercise real ASCII serialization in a disposable directory; no plots.
        with tempfile.TemporaryDirectory() as tmp:
            previous = os.getcwd()
            try:
                os.chdir(tmp)
                with patch.object(Table, 'read', return_value=spectrum):
                    main('combined.fits', 'dataset.pypeit', 4000, 'Observer', 'Reducer', None, no_plot=True)
                exports = list(Path(tmp).glob('combined_*.ascii'))
                self.assertEqual(len(exports), 5)
                for path in exports:
                    data = Table.read(path, format='ascii.no_header', names=['wave', 'flux', 'err'])
                    np.testing.assert_array_equal(data['wave'], [5000., 6000.])
                    np.testing.assert_allclose(data['err'], [.25, .5])
            finally:
                os.chdir(previous)

    def test_errors_and_sorting_for_both_schemas(self):
        prepare = load_function('convert_spec1d.py', 'prepare_spectrum')
        for wave, flux, ivar in [('OPT_WAVE', 'OPT_FLAM', 'OPT_FLAM_IVAR'), ('wave', 'flux', 'ivar')]:
            with self.subTest(schema=wave):
                original = Table({wave: [6000., 4000., 5000.], flux: [60., 40., 50.], ivar: [4., 16., 1.]})
                result, w, f = prepare(original)
                np.testing.assert_array_equal(result[w], [4000., 5000., 6000.])
                np.testing.assert_array_equal(result[f], [40., 50., 60.])
                np.testing.assert_allclose(result['err'], [.25, 1., .5])
                np.testing.assert_array_equal(original[wave], [6000., 4000., 5000.])

    def test_bad_pixels_and_invalid_variances_are_not_exported(self):
        prepare = load_function('convert_spec1d.py', 'prepare_spectrum')
        data = Table({'wave': np.arange(5000., 5007.), 'flux': [1., 2., 3., 4., 5., np.nan, 7.],
                      'ivar': [4., 4., 0., -1., np.nan, 1., 1.],
                      'mask': [True, False, True, True, True, True, True]})
        data['ivar'] = MaskedColumn(data['ivar'], mask=[False] * 6 + [True])
        result, _, _ = prepare(data)
        np.testing.assert_array_equal(result['wave'], [5000.])
        np.testing.assert_allclose(result['err'], [.5])

    def test_fully_invalid_spectrum_fails(self):
        prepare = load_function('convert_spec1d.py', 'prepare_spectrum')
        with self.assertRaisesRegex(ValueError, 'no valid pixels'):
            prepare(Table({'wave': [5000.], 'flux': [1.], 'ivar': [0.]}))

    def test_mixed_target_metadata_fails_before_reading_fits(self):
        header = load_function('convert_spec1d.py', 'create_header')
        contents = ('scidir = sci/test\n'
                    '|filename|frametype|target|decker|dispname|mjd|exptime|\n'
                    '|one.fits|science|Target1|slit1|gr4|60000|600|\n'
                    '|two.fits|science|Target2|slit1|gr4|60000.01|600|\n')
        header.__globals__.update(table=table, open=lambda *a, **k: io.StringIO(contents))
        with self.assertRaisesRegex(ValueError, 'multiple objects'):
            header('test.pypeit', 'Observer', 'Reducer')


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.validate = load_function('create_datasets.py', 'validate_science_setup')
        self.summary = Table({'DETWIN1': ['window_a', 'window_a'],
                              'ALGRNM': ['gr4', 'gr4'], 'ALAPRTNM': ['slit1', 'slit1']})

    def test_one_setup_passes(self):
        self.assertEqual(self.validate(self.summary, [True, True]), 'window_a')

    def test_each_configuration_mismatch_fails(self):
        for key in self.summary.colnames:
            with self.subTest(keyword=key):
                summary = self.summary.copy()
                summary[key][1] = 'x'
                with self.assertRaisesRegex(ValueError, key):
                    self.validate(summary, [True, True])

    def test_empty_selection_fails(self):
        with self.assertRaisesRegex(ValueError, 'DETWIN1'):
            self.validate(self.summary, [False, False])

    def test_undefined_setup_fails(self):
        self.summary['DETWIN1'] = MaskedColumn(self.summary['DETWIN1'], mask=[False, True])
        with self.assertRaisesRegex(ValueError, 'DETWIN1'):
            self.validate(self.summary, [True, True])


if __name__ == '__main__':
    unittest.main()
