"""Resolve a PypeIt trace and its contributing files without guessing from a directory."""
from pathlib import Path
import re
import numpy as np
from astropy.io import fits
from astropy.table import Table


def select_trace(catalogue, objid):
    names = list(catalogue['name'])
    if not names or len(set(names)) != len(names):
        raise ValueError('Empty or ambiguous trace catalogue')
    if objid is None:
        if len(names) != 1:
            raise ValueError('Specify --objid for multiple traces: ' + ', '.join(names))
        return names[0]
    if str(objid).isdecimal() and int(objid) < len(names):
        return names[int(objid)]
    if objid in names:
        return objid
    raise ValueError(f'Invalid --objid {objid}')


def read_spectrum(fname, objid):
    path = Path(fname)
    with fits.open(path) as hdus:
        if len(hdus) == 2 and hdus[1].header.get('DMODCLS') == 'OneSpec':
            if objid is not None:
                raise ValueError('Cannot select a trace from a combined spectrum')
            if not hdus[1].header.get('FLUXED'):
                raise ValueError('Expected a flux-calibrated OneSpec')
            return Table(hdus[1].data), None
        cat = Table.read(path.with_suffix('.txt'), format='ascii.fixed_width')
        trace = select_trace(cat, objid)
        if [h.name for h in hdus].count(trace) != 1:
            raise ValueError(f'Expected exactly one FITS extension for {trace}')
        return Table(hdus[trace].data), trace


def coadd_inputs(history):
    # FITS splits long HISTORY records at 72 characters, including quoted names.
    text = ''.join(history).split('PypeIt DID NOT COADD')[0]
    count = re.search(r'PypeIt Coadded (\d+) objects from (\d+) spec1d files', text)
    pairs = re.findall(r'From "([^"/]+)"(SPAT[0-9]+-SLIT[0-9]+-DET[0-9]+)', text)
    if not count or not pairs or any(int(n) != len(pairs) for n in count.groups()):
        raise ValueError('Incomplete ALFOSC coadd history. Supply the original coadd for a telluric correction.')
    return pairs


def contributors(fname, trace, scidir, parent=None):
    if trace is not None:
        if parent:
            raise ValueError('--coadd-parent only applies to a telluric correction')
        pairs = [(Path(fname), trace)]
    else:
        if parent:
            with fits.open(fname) as child, fits.open(parent) as source:
                # PypeIt removes zero-wavelength padding when saving telluric products.
                original = source[1].data
                original = original[original['wave'] > 1]
                corrected = child[1].data
                valid = corrected['mask'].astype(bool)
                if ('telluric' not in child[1].columns.names or
                        any(child[0].header[k] != source[0].header[k]
                            for k in ('TARGET', 'MJD', 'DISPNAME', 'DECKER')) or
                        not np.array_equal(corrected['wave'], original['wave']) or
                        not valid.any() or not np.allclose(
                            corrected['flux'][valid] * corrected['telluric'][valid],
                            original['flux'][valid], rtol=1e-6, atol=1e-12)):
                    raise ValueError('Telluric spectrum does not match coadd parent')
        pairs = [(Path(scidir) / file, name) for file, name in
                 coadd_inputs(fits.getheader(parent or fname).get('HISTORY', []))]
    inputs = {}
    for file, name in pairs:
        with fits.open(file) as hdus:
            header = hdus[0].header
            raw = header['FILENAME']
            if raw in inputs or [h.name for h in hdus].count(name) != 1:
                raise ValueError(f'Duplicate exposure or missing trace in {file}')
            # Multi-frame extractions need a different mapping to the dataset.
            history = list(header.get('HISTORY', []))
            if 'Combining frames:' in history:
                start = history.index('Combining frames:') + 1
                end = history.index('Calibration frames:', start)
                if history[start:end] != [f'"{raw}"']:
                    raise ValueError(f'Cannot verify raw membership for {file}')
            inputs[raw] = (header, hdus[name].header, name)
    return inputs
