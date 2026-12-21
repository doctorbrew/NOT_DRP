"""Offline, observer-frame ALFOSC QA against ZTF difference photometry."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from astropy import units as u
from astropy.constants import c
from astropy.io import fits
from scipy.interpolate import PchipInterpolator

# Pin the sampled SVO photon responses used in the validation. Fail on service changes.
HASHES = {
    'g': '93f3058382cab11609579f999178a527916a9f63f8be01dbca9ff1e46a9c0100',
    'r': '754e2be11327a57dc7c3b04b264fad2209b31e3e2e6fff9789f9459836c13380',
}
K = 2.5 / np.log(10.0)
C_A = c.to_value(u.AA / u.s)
AB = u.MagUnit(3631 * u.Jy)  # sncosmo AB convention


def magnitude(ujy):
    return float((ujy * u.uJy).to_value(AB))


def filters(directory, download=False):
    """Use only the exact SVO response for each requested ID."""
    directory = Path(directory)
    cached = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in directory.glob('*.xml')}
    for band, digest in HASHES.items():
        name = 'Palomar/ZTF.' + band
        url = 'https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=Palomar%2FZTF.' + band + '&VERB=2'
        if digest not in cached:
            if not download:
                raise ValueError(f'Missing verified {name} XML in {directory}')
            import requests

            response = requests.get(url, timeout=30)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != digest:
                raise ValueError(f'Changed SVO profile for {name}. Review before use')
            directory.mkdir(parents=True, exist_ok=True)
            cached[digest] = directory / (digest + '.xml')
            with cached[digest].open('xb') as f:
                f.write(response.content)
        doc = ElementTree.parse(cached[digest])
        params = {p.get('name'): p.get('value') for p in doc.iter('PARAM')}
        if (params['filterID'], params['WavelengthUnit'], params['DetectorType']) != (
            name,
            'Angstrom',
            '1',
        ):
            raise ValueError('Expected ZTF photon response in Angstrom')
        x, y = np.array([[float(e.text) for e in row.findall('TD')] for row in doc.iter('TR')]).T
        if not (np.all(np.isfinite(x + y)) and np.all(np.diff(x) > 0) and np.all(y >= 0) and y.max() > 0):
            raise ValueError('Invalid throughput')
        yield band, (x, y), dict(
            filter_id=name,
            sha256=digest,
            url=url,
            detector='photon',
            support_A=[float(x[0]), float(x[-1])],
            source='verified XML',
            svo_pivot_A=float(params['WavelengthPivot']),
        )


def synthetic(data, curve, step=0.25):
    """Integrate F_lambda in 1e-17 cgs/A. Propagate diagonal errors through interpolation."""
    wave, flux, iv, mask = [np.asarray(data[k], float).ravel() for k in ('wave', 'flux', 'ivar', 'mask')]
    valid = (mask == 1) & np.isfinite(wave + flux + iv) & (iv > 0)
    idx = np.flatnonzero(valid)[np.argsort(wave[valid])]
    w, f, iv = wave[idx], flux[idx], iv[idx]
    x, trans = curve
    if len(w) < 2 or w[0] > x[0] or w[-1] < x[-1] or np.any(np.diff(w) <= 0):
        return {'flags': ['incomplete_spectrum']}
    z = np.linspace(x[0], x[-1], 1 + int(np.ceil(np.ptp(x) / step)))
    t = np.interp(z, x, trans)
    t[[0, -1]] *= 0.5
    i = np.searchsorted(w, z).clip(1, len(w) - 1)
    span = w[i] - w[i - 1]
    frac = (z - w[i - 1]) / span
    ab_weight = t / z
    norm = np.sum(ab_weight)
    gap = span > 12
    lost = float(ab_weight[gap].sum() / norm)
    out = dict(flags=[], max_gap_A=float(span.max()), gap_weight=lost)
    if span.max() > 50 or lost > 0.03:
        out['flags'].append('incomplete_spectrum')
        return out
    if gap.any():
        out['flags'].append('masked_interval')
        out['gaps_A'] = [[float(w[j - 1]), float(w[j])] for j in np.unique(i[gap])]
    # uJy from 10^-17 erg/cm2/s/A. Do not renormalize away missing throughput.
    a = z * t * 1e12 / (C_A * norm)
    coeff = np.bincount(i - 1, a * (1 - frac), len(w)) + np.bincount(i, a * frac, len(w))
    uj = float(coeff @ f)
    if not np.isfinite(uj) or uj <= 0:
        out['flags'].append('nonpositive_flux')
        return out
    out.update(
        synthetic_ab=magnitude(uj),
        flux_uJy=uj,
        diag_err_mag=float(K * np.linalg.norm(coeff / np.sqrt(iv)) / uj),
        gap_interpolated_uJy=float(a[gap] @ np.interp(z[gap], w, f)),
    )
    if out['diag_err_mag'] > 0.15:
        out['flags'].append('weak_spectrum')
    return out


def nightly(records, target, mid, band):
    """Filter Fritz AB detections, deduplicate alerts and form weighted nightly means."""
    pool = []
    for r in records:
        if r['obj_id'] != target or r['filter'] != 'ztf' + band or r['instrument_name'] != 'ZTF':
            continue
        if r.get('mag') in ('', None) or r.get('magerr') in ('', None):
            continue
        if r['magsys'].lower() != 'ab':
            raise ValueError('Require AB magnitudes')
        t, m, e = (float(r[key]) for key in ('mjd', 'mag', 'magerr'))
        if np.isfinite(t + m + e) and abs(t - mid) < 13 and 0 < e <= K / 5:
            pool.append(({'alert_fp': 0, 'fp': 1}.get(r.get('origin'), 2), e, t, m))
    chosen = []
    for _, e, t, m in sorted(pool):
        if not any(abs(t - z[0]) * 86400 < 3 for z in chosen):
            flux = 3631e6 * 10 ** (-0.4 * m)
            chosen.append((t, flux, flux * e / K))
    points = []
    for day in sorted({int(p[0]) for p in chosen}):
        times, flux, err = np.array([p for p in chosen if int(p[0]) == day]).T
        weights = err**-2
        value = np.average(flux, weights=weights)
        scale = max(1.0, np.sqrt(np.sum(weights * (flux - value) ** 2) / max(len(flux) - 1, 1)))
        points.append((np.average(times, weights=weights) - mid, value, scale / np.sqrt(weights.sum())))
    return points


def estimate(points, max_days=3.0):
    """Use a bracketing flux estimate. Track curvature separately from statistical noise."""
    if len(points) == 0:
        return {'flags': ['no_photometry']}
    t, f, s = np.array(points).T
    j = np.searchsorted(t, 0.0)
    if j < len(t) and abs(t[j]) < 1e-9:
        return dict(
            flags=[],
            before=0.0,
            after=0.0,
            ab=magnitude(f[j]),
            err_mag=K * s[j] / f[j],
            uJy=f[j],
            model_span_mag=0.0,
        )
    if j == 0 or j == len(t):
        return {'flags': ['unbracketed']}
    lo, hi = t[j - 1 : j + 1]
    weights = np.array([hi, -lo]) / (hi - lo)
    ref = weights @ f[j - 1 : j + 1]
    err = K * np.linalg.norm(weights * s[j - 1 : j + 1]) / ref
    mags = -2.5 * np.log10(f / 3631e6)
    models = [
        magnitude(ref),
        np.interp(0, t, mags),
        magnitude(PchipInterpolator(t, f)(0)),
        float(PchipInterpolator(t, mags)(0)),
    ]
    if j >= 2 and len(t) >= j + 2:
        local = slice(j - 2, j + 2)
        models.append(np.polyfit(t[local], mags[local], 2, w=f[local] / s[local])[-1])
    flags = []
    if hi - lo > max_days or np.ptp(models) > 0.15:
        flags.append('sparse_timing')
    return dict(
        flags=flags,
        before=lo,
        after=hi,
        ab=models[0],
        err_mag=err,
        uJy=ref,
        model_span_mag=float(np.ptp(models)),
        model_range_ab=[min(models), max(models)],
    )


def assess(bands):
    flags = {flag for b in bands.values() for flag in b['flags'] + b['photometry']['flags']}
    if any('delta_mag' not in b for b in bands.values()):
        return dict(flags=sorted(flags), status='incomplete')
    g, r = bands['g'], bands['r']
    colour = g['delta_mag'] - r['delta_mag']
    if abs(colour) > 0.15:
        flags.add('colour_mismatch')
    if max(abs(b['delta_mag']) for b in (g, r)) > 0.2:
        flags.add('flux_mismatch')
    if any(b.get('model_span_mag', 0) > 0.2 for b in (g, r)):
        flags.add('spatial_model_sensitive')
    # A large ratio alone cannot distinguish host light from an erroneous flux scale.
    if all(b.get('original_ratio', 0) > 1.5 and b.get('removed_fraction', 0) > 0.3 for b in (g, r)):
        flags.add('probable_host_contamination')
    if flags & {'colour_mismatch', 'flux_mismatch'} and not flags & {
        'sparse_timing',
        'probable_host_contamination',
        'spatial_model_sensitive',
        'masked_interval',
        'weak_spectrum',
        'unconstrained_variant',
        'poor_spatial_fit',
    }:
        flags.add('check_calibration')
    return dict(flags=sorted(flags), status='review' if flags else 'consistent', delta_gr=colour)


def validate(path, records, profiles, mid=None, max_days=3.0):
    with fits.open(path) as hdus:
        h = hdus[0].header
        trial = h.get('QAONLY', False)
        if trial and 'POINT' not in hdus:
            raise ValueError('Expected a science coadd or a host extraction with a POINT extension')
        if h['PYP_SPEC'] != 'not_alfosc' or not (trial or hdus[1].header.get('FLUXED', False)):
            raise ValueError('Require a fluxed ALFOSC coadd or a host extraction trial')
        if trial:
            mid = h['MJD'] + h['EXPTIME'] / 172800.0
        if mid is None or not np.isfinite(mid) or abs(mid - h['MJD']) > 1:
            raise ValueError('Supply the exposure-weighted midpoint MJD for the coadd')
        if not np.isfinite(max_days) or max_days <= 0:
            raise ValueError('Maximum bracket duration must be positive')
        bands = {}
        for band, curve, meta in profiles:
            points = nightly(records, h['TARGET'], mid, band)
            phot = estimate(points, max_days)
            b = synthetic(hdus['POINT' if trial else 1].data, curve)
            if trial:
                tab = hdus['POINT'].data
                select = tab['mask'] & (tab['wave'] >= curve[0][0]) & (tab['wave'] <= curve[0][-1])
                if select.any():
                    b['median_chi2red'] = float(np.median(tab['chi2red'][select]))
                    if b['median_chi2red'] > 2.0:
                        b['flags'].append('poor_spatial_fit')
            bands[band] = b
            b.update(profile=meta, photometry=phot)
            if 'synthetic_ab' not in b:
                continue
            if 'ab' in phot:
                b.update(delta_mag=b['synthetic_ab'] - phot['ab'], ratio=b['flux_uJy'] / phot['uJy'])
            if trial:
                variants = {u.name: synthetic(u.data, curve) for u in hdus[2:]}
                b['variants'] = variants
                original = variants.pop('ORIGINAL')
                b['original'] = original
                if 'flux_uJy' in original:
                    b['removed_fraction'] = 1 - b['flux_uJy'] / original['flux_uJy']
                    if 'uJy' in phot:
                        b['original_ratio'] = original['flux_uJy'] / phot['uJy']
                else:
                    b['flags'].append('missing_baseline')
                values = [z['synthetic_ab'] for z in variants.values() if 'synthetic_ab' in z]
                if len(values) != len(variants):
                    b['flags'].append('unconstrained_variant')
                b['model_span_mag'] = float(np.ptp(values + [b['synthetic_ab']]))
        if set(bands) != {'g', 'r'}:
            raise ValueError('Expected both ZTF bands')
        review = assess(bands)
        if trial and review['status'] == 'consistent':
            review['status'] = 'review'
            review['flags'].append('experimental_extraction')
        return dict(
            target=h['TARGET'],
            mid_mjd=mid,
            max_days=max_days,
            experimental=bool(trial),
            bands=bands,
            **review,
        )


def read_photometry(path):
    with Path(path).open() as f:
        if Path(path).suffix.lower() == '.csv':
            return list(csv.DictReader(f))
        raw = json.load(f)
        return raw['data'] if isinstance(raw, dict) else raw


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spectrum', type=Path)
    parser.add_argument('photometry', type=Path)
    parser.add_argument('filters', type=Path, help='Directory of pinned SVO XML responses')
    parser.add_argument('report', type=Path)
    parser.add_argument('--mid-mjd', type=float)
    parser.add_argument('--max-days', type=float, default=3.0)
    parser.add_argument('--download-filters', action='store_true')
    args = parser.parse_args()
    result = validate(
        args.spectrum,
        read_photometry(args.photometry),
        filters(args.filters, args.download_filters),
        args.mid_mjd,
        args.max_days,
    )
    for key in ('spectrum', 'photometry'):
        source = getattr(args, key)
        result[key] = dict(file=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    report = json.dumps(result, allow_nan=False, indent=2)
    with args.report.open('x') as out:
        out.write(report + '\n')
    print(result['status'], *result['flags'])
