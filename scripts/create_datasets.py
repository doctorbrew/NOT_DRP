#!/usr/bin/env python
import click
import json
from pathlib import Path
import ccdproc
import astropy.coordinates as coordinates
import astropy.units as u
import astropy.time as time
import numpy as np
import jinja2
import os

if __package__:
    from .acquisition import automatic
    from .nightly_hook import logged
else:
    from acquisition import automatic
    from nightly_hook import logged


ALFOSC_HEADERS = [
    'DATE-OBS',
    'RA',
    'DEC',
    'IMAGETYP',
    'IMAGECAT',
    'OBJECT',
    'EXPTIME',
    'ALGRNM',   # grism wheel
    'ALAPRTNM', # slit wheel
    'DETWIN1',  # det layout
    'FILENAME', 'OBS_MODE', 'DETXBIN', 'DETYBIN',
    'ALFLTNM', 'FAFLTNM', 'FBFLTNM',
    'AIRMASS'
]



PYPEIT_TEMPLATE = jinja2.Template("""
# User-defined execution parameters
[rdx]
spectrograph = not_alfosc
scidir = {{ sci_dir }}
qadir = {{ qa_dir }}

[calibrations]
calib_dir = {{ calibs_dir }}

# Setup
setup read
 Setup B:
   --:
     binning: {{ raw_files[-1].binning }}
     dichroic: none
     disperser:
       angle: none
       name: {{ grism }}
     slit:
       decker: {{ slit }}
       slitlen: none
       slitwid: none
setup end

# Read in the data
data read
 path {{ raw_data_dir }}
|        filename | frametype |            ra |           dec |          target | dispname |   decker | binning |                mjd |         airmass |  exptime |
{% for x in raw_files -%}
| {{ x.filename }}| {{ x.frametype }} | {{ x.ra }} | {{ x.dec }} | {{ x.target }} | {{ x.grism }} | {{ x.slit }} | {{ x.binning }} | {{ x.mjd }} | {{ x.airmass }} | {{ x.exptime }} |
{% endfor %}
data end
""")

def extract_frame(rows, idx, frametype):
    h = rows[idx]
    ret = {
        'filename': os.path.basename(h['file']),
        'frametype': frametype,
        'ra': h['RA'],
        'dec': h['DEC'],
        'target': h['OBJECT'],
        'grism': h['ALGRNM'].replace('#', ''),
        'slit': h['ALAPRTNM'],
        'binning': f"{h['DETYBIN']},{h['DETXBIN']}",
        'mjd': time.Time(h['DATE-OBS']).mjd,
        'airmass': h['AIRMASS'],
        'exptime': h['EXPTIME']
    }
    return ret


def validate_science_setup(summary, frame_idx):
    """Reject exposures that cannot share one instrument configuration."""
    for keyword in ('DETWIN1', 'ALGRNM', 'ALAPRTNM'):
        values = summary[keyword][frame_idx]
        if len(values) == 0 or np.any(np.ma.getmaskarray(values)) or len(np.unique(values)) != 1:
            raise ValueError('Science frames must have one defined %s value; split the dataset by setup.' % keyword)
    return summary['DETWIN1'][frame_idx][0]


DETECTOR = ('DETWIN1', 'DETXBIN', 'DETYBIN')
OPTICS = ('ALGRNM', 'ALAPRTNM', 'ALFLTNM', 'FAFLTNM', 'FBFLTNM')


def raw_spectroscopy(rows):
    original = np.ma.filled(rows['file'] == rows['FILENAME'], False)
    relevant = (rows['OBS_MODE'] == 'SPECTROSCOPY') | (rows['IMAGETYP'] == 'BIAS')
    return rows[original & np.ma.filled(relevant, False)]


def calibration_masks(rows, science, max_hours, offset_flats=False, *, flat_hours=None, report=None):
    """Match lamps to every exposure. Only flats may use the explicit offset fallback."""
    validate_science_setup(rows, science)
    first = np.flatnonzero(science)[0]
    flat_hours = max_hours if flat_hours is None else flat_hours
    if not all(np.isfinite(v) and v > 0 for v in (max_hours, flat_hours)):
        raise ValueError('Lamp time limits must be finite and positive')
    if report is None:
        report = {}
    report.update(arc_hours=max_hours, flat_hours=flat_hours, allow_offset_flats=offset_flats)

    def match(keys):
        same = np.ones(len(rows), dtype=bool)
        for key in keys:
            values = rows[key]
            if np.any(np.ma.getmaskarray(values)[science]) or not str(values[first]).strip():
                raise ValueError(f'Missing {key} in science setup')
            same &= np.ma.filled(values == values[first], False)
            if not same[science].all():
                raise ValueError(f'Mixed science {key}. Split the dataset by setup.')
        return same

    detector = match(DETECTOR)
    setup = detector & match(OPTICS)
    bias = np.ma.filled(rows['IMAGETYP'] == 'BIAS', False)
    biases = bias & detector
    report['bias'] = {'wrong_detector': int((bias & ~detector).sum()),
                      'selected': rows['file'][biases].tolist()}

    # A malformed header on an unrelated object must not stop all targets.
    candidates = setup & np.ma.filled(rows['OBS_MODE'] == 'SPECTROSCOPY', False)
    lamps = np.isin(rows['IMAGETYP'], ['WAVE,LAMP', 'FLAT,LAMP'])
    positions = np.full((len(rows), 2), np.nan)
    times = np.full(len(rows), np.nan)
    for i in np.flatnonzero(science | (candidates & lamps)):
        try:
            ra, dec = float(rows['RA'][i]), float(rows['DEC'][i])
            stamp = time.Time(rows['DATE-OBS'][i]).mjd
            if np.isfinite(ra) and -90 <= dec <= 90 and np.isfinite(stamp):
                positions[i] = ra, dec
                times[i] = stamp
        except (ValueError, TypeError):
            pass
    if not np.isfinite(times[science]).all():
        raise ValueError('Invalid target coordinates or DATE-OBS')
    pos = coordinates.SkyCoord(*positions.T, unit='deg')
    nearby = np.ones(len(rows), dtype=bool)
    for point in pos[science]:
        nearby &= point.separation(pos) < 1 * u.deg
    if not nearby[science].all():
        raise ValueError('Split widely separated science pointings')
    hours = 24 * np.maximum(abs(times-times[science].min()), abs(times-times[science].max()))

    def select(kind, image_type, limit, allow_offset=False):
        pool = np.ma.filled(rows['IMAGETYP'] == image_type, False)
        matched = pool & candidates
        valid = matched & np.isfinite(times)
        timely = valid & (hours <= limit)
        selected = timely & nearby
        offset = bool(allow_offset and not selected.any() and timely.any())
        if offset:
            selected = timely
        report[kind] = dict(wrong_setup=int((pool & ~candidates).sum()),
                            invalid_header=int((matched & ~valid).sum()),
                            outside_time=int((valid & ~timely).sum()),
                            outside_pointing=int((timely & ~selected).sum()),
                            used_offset=offset, selected=rows['file'][selected].tolist())
        return selected

    arcs = select('arc', 'WAVE,LAMP', max_hours)
    flats = select('flat', 'FLAT,LAMP', flat_hours, offset_flats)
    missing = [k for k in ('bias', 'arc', 'flat') if not report[k]['selected']]
    if missing:
        raise ValueError('No compatible ' + ', '.join(missing) + '. Check setup, pointing and time limits.')
    return biases, arcs, flats


def produce_dataset(rows, frame_idx, raw_dir, day, target_name, overwrite, report, **policy):
    if any(c in target_name for c in ('/', '\\', '|', '\n', '\r')) or not target_name.strip():
        raise ValueError('Invalid target name')
    biases, arcs, flats = calibration_masks(rows, frame_idx, report=report, **policy)
    if report['flat']['used_offset']:
        click.echo(f'{target_name}: using off-target flats by request. Review before reduction.', err=True)
    name = f'{day}-{target_name}'
    destination = Path('datasets') / (name + '.pypeit')
    if destination.exists() and not overwrite:
        return 'existing'
    frames = []
    for mask, label in [(biases, 'bias'), (arcs, 'tilt,arc'), (flats, 'trace,illumflat,pixelflat'),
                        (frame_idx, 'science')]:
        frames.extend(extract_frame(rows, idx, label) for idx in np.flatnonzero(mask))
    content = PYPEIT_TEMPLATE.render(raw_files=frames, grism=frames[-1]['grism'],
                                     slit=frames[-1]['slit'], raw_data_dir=raw_dir,
                                     calibs_dir=f'calibs/{name}', sci_dir=f'sci/{name}', qa_dir=f'QA/{name}')
    with destination.open('w' if overwrite else 'x') as stream:
        stream.write(content)
    return 'written'


@click.command()
@click.argument('day')
@click.option('--overwrite', is_flag=True, help='Replace existing valid configurations.')
@click.option('--max-hours', type=click.FloatRange(min=0, min_open=True), default=2., show_default=True,
              help='Maximum lamp separation from every exposure in hours.')
@click.option('--offset-flats', is_flag=True, help='Allow setup-matched offset flats for science only.')
@click.option('--standard-flat-hours', type=click.FloatRange(min=0, min_open=True),
              help='Separate flat time limit for standards only. Defaults to --max-hours.')
@click.option('--standard-offset-flats', is_flag=True, help='Allow offset flats for standards only.')
@click.option('--target', multiple=True, help='Only run these exact names. Prefix standards with STD-.')
@click.option('--report', type=click.Path(path_type=Path, dir_okay=False), help='New JSON summary path.')
@click.option('--no-acquisition', is_flag=True, help='Skip nightly acquisition QA.')
@click.option('--offline', is_flag=True, help='Use cached acquisition references only.')
@logged('Dataset preparation', 'day', auto_open=True)
def main(day, overwrite, max_hours, offset_flats, standard_flat_hours, standard_offset_flats,
         target, report, no_acquisition, offline):
    """Generate independent datasets and report all rejected targets before exiting."""
    if Path(day).name != day or day in ('', '.', '..'):
        raise click.UsageError('Expected a night directory name')
    if report and report.exists():
        raise click.UsageError('Use a new report path')
    raw_dir = Path('raw') / day
    if not raw_dir.is_dir():
        raise click.ClickException(f'Missing {raw_dir}')
    hdrs = ccdproc.ImageFileCollection(str(raw_dir), keywords=ALFOSC_HEADERS)
    if hdrs.summary is None:
        raise click.ClickException('No input frames')
    rows = raw_spectroscopy(hdrs.summary)
    groups = {}
    for standard in (True, False):
        kind, category = ('STD', 'CALIB') if standard else ('OBJECT', 'SCIENCE')
        use = np.ma.filled((rows['IMAGETYP'] == kind) & (rows['IMAGECAT'] == category), False)
        for obj in np.unique(rows['OBJECT'][use]):
            name = ('STD-' if standard else '') + str(obj)
            if name in groups:
                raise click.ClickException(f'Ambiguous dataset name {name}')
            groups[name] = standard, use & np.ma.filled(rows['OBJECT'] == obj, False)
    if not groups:
        raise click.ClickException('No original spectroscopic targets. Check OBS_MODE and FILENAME.')
    unknown = set(target) - groups.keys()
    if unknown:
        raise click.UsageError(f'Unknown targets: {sorted(unknown)}')
    if not no_acquisition and any(not groups[name][0] for name in (target or groups)):
        automatic(str(raw_dir), offline)
    Path('datasets').mkdir(exist_ok=True)
    summary = {}
    for name, (standard, mask) in groups.items():
        if target and name not in target:
            continue
        entry = dict(standard=standard, exposures=rows['file'][mask].tolist())
        summary[name] = entry
        try:
            entry['status'] = produce_dataset(
                rows, mask, raw_dir, day, name, overwrite, entry, max_hours=max_hours,
                flat_hours=standard_flat_hours if standard else None,
                offset_flats=standard_offset_flats if standard else offset_flats)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            entry.update(status='rejected', reason=str(exc))
        click.echo(f"{name}: {entry['status']} {entry.get('reason', '')}".rstrip())
    if report:
        with report.open('x') as stream:
            json.dump(dict(day=day, targets=summary), stream, indent=2, allow_nan=False)
    rejected = sum(item['status'] == 'rejected' for item in summary.values())
    if rejected:
        raise click.ClickException(f'{rejected}/{len(summary)} rejected. Other datasets retained.')


if __name__ == '__main__':
    main()
