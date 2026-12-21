import unittest
from astropy.table import Table
import numpy as np
from scripts.create_datasets import calibration_masks, raw_spectroscopy


class Lamps(unittest.TestCase):
    def setUp(self):
        self.rows = Table(dict(
            file=['a', 'b', 'c', 'd'], FILENAME=['a', 'b', 'c', 'd'],
            OBJECT=['target']*4, RA=[20.]*4, DEC=[30.]*4,
            IMAGETYP=['OBJECT', 'BIAS', 'WAVE,LAMP', 'FLAT,LAMP'],
            OBS_MODE=['SPECTROSCOPY']*4, DETWIN1=['full']*4,
            DETXBIN=[1]*4, DETYBIN=[1]*4, ALGRNM=['4']*4, ALAPRTNM=['1']*4,
            ALFLTNM=['Open']*4, FAFLTNM=['Open']*4, FBFLTNM=['Open']*4))
        self.rows['DATE-OBS'] = ['2026-01-01T01:00:00']*4
        self.science = np.array([True, False, False, False])

    def test_bad_arc_never_borrowed(self):
        calibration_masks(self.rows, self.science, 2)
        for key, value in [('RA', 33), ('ALAPRTNM', '2'), ('ALGRNM', '5'),
                           ('DETXBIN', 2), ('DATE-OBS', '2026-01-01T12:00:00')]:
            rows = self.rows.copy()
            rows[key][2] = value
            with self.assertRaisesRegex(ValueError, 'arc'):
                calibration_masks(rows, self.science, 2, True)

    def test_offset_flat_opt_in_keeps_setup_check(self):
        self.rows['RA'][3] = 90
        with self.assertRaisesRegex(ValueError, 'flat'):
            calibration_masks(self.rows, self.science, 2)
        calibration_masks(self.rows, self.science, 2, True)
        self.rows['DETWIN1'][3] = 'crop'
        with self.assertRaisesRegex(ValueError, 'flat'):
            calibration_masks(self.rows, self.science, 2, True)

    def test_reject_derived_and_imaging_frames(self):
        self.rows['file'][0] = 'x'
        self.rows['OBS_MODE'][2] = 'IMAGING'
        self.assertEqual(list(raw_spectroscopy(self.rows)['file']), ['b', 'd'])

    def test_require_proximity_to_both_endpoints(self):
        rows = self.rows.copy()
        rows.add_row(rows[0])
        rows['RA'] = [20., 20., 19., 20., 21.]
        science = np.array([True, False, False, False, True])
        with self.assertRaisesRegex(ValueError, 'arc'):
            calibration_masks(rows, science, 2, True)

    def test_only_extend_flat_window(self):
        self.rows['DATE-OBS'][3] = '2026-01-01T04:30:00'
        with self.assertRaisesRegex(ValueError, 'flat'):
            calibration_masks(self.rows, self.science, 2)
        calibration_masks(self.rows, self.science, 2, flat_hours=4)
        self.rows['DATE-OBS'][2] = '2026-01-01T04:30:00'
        with self.assertRaisesRegex(ValueError, 'arc'):
            calibration_masks(self.rows, self.science, 2, flat_hours=4)

    def test_invalid_unrelated_header_and_local_preference(self):
        rows = self.rows.copy()
        rows.add_row(rows[3])
        rows.add_row(rows[3])
        rows['DATE-OBS'][4] = 'bad'
        rows['RA'][5] = 90
        report = {}
        calibration_masks(rows, self.science.tolist()+[False, False], 2, True, report=report)
        self.assertEqual(report['flat']['selected'], ['d'])
        self.assertFalse(report['flat']['used_offset'])
        self.assertEqual(report['flat']['invalid_header'], 1)

    def test_reject_one_target_and_publish_other(self):
        import json
        from pathlib import Path
        from click.testing import CliRunner
        from astropy.io import fits
        from scripts.create_datasets import main
        runner = CliRunner()
        with runner.isolated_filesystem():
            folder = Path('raw/2025-03-11')
            folder.mkdir(parents=True)
            rows = self.rows.copy()
            rows.add_row(rows[0])
            rows.add_row(rows[2])
            rows['RA'][4:] = 90.
            for i, row in enumerate(rows):
                hdr = fits.Header({k: row[k] for k in rows.colnames if k != 'file'})
                hdr['FILENAME'] = f'A{i}.fits'
                hdr['AIRMASS'] = 1.1
                hdr['EXPTIME'] = 10.
                hdr['IMAGECAT'] = 'SCIENCE' if i == 0 else 'CALIB'
                if i == 4:
                    hdr['IMAGETYP'] = 'STD'
                    hdr['OBJECT'] = 'Feige34'
                fits.PrimaryHDU(header=hdr).writeto(folder/hdr['FILENAME'])
            result = runner.invoke(main, ['2025-03-11','--no-acquisition','--no-open-log','--report','night.json','--offset-flats'])
            self.assertEqual(result.exit_code, 1, result.output)
            data = json.loads(Path('night.json').read_text())['targets']
            self.assertEqual(data['target']['status'], 'written')
            self.assertEqual(data['STD-Feige34']['status'], 'rejected')
            self.assertIn('flat', data['STD-Feige34']['reason'])
            self.assertTrue(Path('datasets/2025-03-11-target.pypeit').is_file())
            args = ['2025-03-11','--no-open-log','--target','STD-Feige34','--standard-offset-flats','--report','std.json']
            result = runner.invoke(main, args)
            self.assertEqual(result.exit_code, 0, result.output)
            data = json.loads(Path('std.json').read_text())['targets']
            self.assertEqual(list(data), ['STD-Feige34'])
            self.assertTrue(data['STD-Feige34']['flat']['used_offset'])
            self.assertEqual(data['STD-Feige34']['arc']['selected'], ['A5.fits'])
            self.assertNotEqual(runner.invoke(main, args).exit_code, 0)
