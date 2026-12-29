"""Fritz notebook regressions; no credentials, plots, or network required."""
import ast
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted([*ROOT.glob('upload_fritz*.ipynb'), *ROOT.glob('scripts/upload_fritz*.ipynb')])


def notebook_sources(path):
    return [''.join(c['source']) for c in json.loads(path.read_text())['cells']]


def load_notebook_helpers(path):
    namespace = {'myToken': 'test-token'}
    source = next(s for s in notebook_sources(path) if 'from fritz_upload import' in s)
    exec(compile(source, str(path), 'exec'), namespace)
    return namespace


class NotebookTests(unittest.TestCase):
    def test_credentials_are_environment_only_and_outputs_are_empty(self):
        self.assertTrue(NOTEBOOKS)
        for path in NOTEBOOKS:
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text())
                sources = notebook_sources(path)
                self.assertTrue(any('myToken = os.environ["FRITZ_TOKEN"]' in s for s in sources))
                self.assertFalse(any('print(headers)' in s for s in sources))
                for cell in notebook['cells']:
                    if cell['cell_type'] == 'code':
                        self.assertEqual(cell['outputs'], [])
                        self.assertIsNone(cell['execution_count'])

    def test_both_header_delimiters_preserve_all_rows(self):
        for path in NOTEBOOKS:
            env = load_notebook_helpers(path)
            for delimiter in [': ', '=']:
                with self.subTest(notebook=path.name, delimiter=delimiter), tempfile.TemporaryDirectory() as tmp:
                    filename = Path(tmp) / 'selected.ascii'
                    contents = f'# OBJECT{delimiter}Target\n# DATE-OBS{delimiter}2026-01-02T03:04:05\n5000 10 0.5\n5001 20 1\n'
                    filename.write_text(contents)
                    spectrum, metadata, raw = env['read_upload_spectrum'](filename)
                    self.assertEqual(len(spectrum), 2)
                    self.assertEqual(metadata['OBJECT'], 'Target')
                    self.assertEqual(metadata['DATE-OBS'], '2026-01-02T03:04:05')
                    self.assertEqual(raw, contents)

    @patch('builtins.input', side_effect=lambda prompt: prompt.split("Type ")[1].split(" to confirm")[0])
    def test_payload_uses_selected_file_and_consistent_source_groups(self, confirmation):
        for path in NOTEBOOKS:
            payload_source = next((s for s in notebook_sources(path) if 'selected_file = files[idx_file]' in s), None)
            if payload_source is None:
                continue  # PyNOT builds its own spectrum, rather than selecting ASCII files.
            with self.subTest(notebook=path.name), tempfile.TemporaryDirectory() as tmp:
                filename = Path(tmp) / 'selected.ascii'
                contents = '# OBJECT=Selected\n# DATE-OBS: 2026-01-02T03:04:05\n5000 10 0.5\n'
                filename.write_text(contents)
                calls = []
                def groups(source):
                    calls.append(source)
                    return [{'id': 42}]
                env = load_notebook_helpers(path)
                env.update(np=np, files=[str(filename)], idx_file=0, fritz_object_name=None,
                           ztf_name='ZTF-alias', get_groups=groups,
                           _data=SimpleNamespace(meta={'comments': ['OBJECT=Wrong', 'DATE-OBS=Wrong']}))
                exec(compile(payload_source, str(path), 'exec'), env)
                expected = 'ZTF-alias' if 'diffTNSZTF' in path.name else 'Selected'
                self.assertEqual(env['data']['obj_id'], expected)
                self.assertEqual(calls, [expected])
                self.assertEqual(env['data']['group_ids'], [42])
                self.assertEqual(env['data']['observed_at'], '2026-01-02T03:04:05')
                self.assertEqual(env['data']['ascii'], contents)
                if 'diffTNSZTF' not in path.name and path.name.startswith('upload_fritz_avinash'):
                    env['fritz_object_name'] = 'ZTF-override'
                    exec(compile(payload_source, str(path), 'exec'), env)
                    self.assertEqual(env['data']['obj_id'], 'ZTF-override')
                    self.assertEqual(calls[-1], 'ZTF-override')

    def test_extra_sharing_requires_opt_in(self):
        for path in NOTEBOOKS:
            env = load_notebook_helpers(path)
            self.assertEqual(env['extra_group_ids'], [])
            self.assertEqual(env['recipients']([42], [42, 99]), [42, 99])
            with self.assertRaises(ValueError):
                env['recipients']([])

    @patch.dict(os.environ, {'FRITZ_TOKEN': 'test-token'})
    def test_group_lookup_encodes_id_and_propagates_http_failure(self):
        for path in NOTEBOOKS:
            with self.subTest(notebook=path.name):
                env = load_notebook_helpers(path)
                response = SimpleNamespace(status_code=200, reason='OK',
                    raise_for_status=lambda: None, json=lambda: {'data': {'groups': [{'id': 1}]}})
                with patch.object(env['requests'], 'request', return_value=response) as request:
                    self.assertEqual(env['get_groups']('name/with space'), [{'id': 1}])
                    self.assertTrue(request.call_args.args[1].endswith('name%2Fwith%20space'))
                    self.assertEqual(request.call_args.kwargs['timeout'], 30)
                with patch.object(env['requests'], 'request', side_effect=env['requests'].HTTPError('denied')):
                    with self.assertRaises(env['requests'].HTTPError):
                        env['get_groups']('Target')

    def test_missing_metadata_fails_before_upload(self):
        env = load_notebook_helpers(ROOT / 'scripts/upload_fritz_pypeit.ipynb')
        with tempfile.TemporaryDirectory() as tmp:
            filename = Path(tmp) / 'missing.ascii'
            filename.write_text('# OBJECT=Target\n5000 1 0.1\n')
            with self.assertRaisesRegex(ValueError, 'DATE-OBS'):
                env['read_upload_spectrum'](filename)

    def test_all_notebook_code_cells_parse(self):
        from IPython.core.inputtransformer2 import TransformerManager
        self.assertTrue(NOTEBOOKS)
        for path in NOTEBOOKS:
            for index, cell in enumerate(json.loads(path.read_text())['cells']):
                if cell['cell_type'] == 'code':
                    with self.subTest(notebook=path.name, cell=index):
                        ast.parse(TransformerManager().transform_cell(''.join(cell['source'])))


if __name__ == '__main__':
    unittest.main()
