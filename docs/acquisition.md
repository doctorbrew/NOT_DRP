# ALFOSC acquisition and slit placement

## When it runs

Dataset creation checks every original science visit in the raw night,
including exposures after midnight. The checked reduction runner does the
same for an existing science dataset with one raw path. It skips standards
and `--check-only`. Running the external `run_pypeit` command directly on an
existing file bypasses these hooks. Acquisition QA needs no extracted
spectra, coadd, or catalogue of trace IDs.

The automatic check prints its output directory and results. Warnings do
not block extraction or pick a trace. Use `--no-acquisition` on either
pipeline command to skip it. Use `--offline` to disable acquisition queries.
This option has no effect on PypeIt's own calibration downloads.

To check archived data without changing that reduction, run from NOT_DRP

```bash
python scripts/acquisition.py ../notreduce/2026-12-19/raw/2026-12-19
python scripts/acquisition.py ../notreduce/2026-12-19/raw/2026-12-19 --offline
```

The standalone command writes a fresh run and exits nonzero for missing
or unregistered visits. The default root is `QA/acquisition`. Set
`--output PATH` on the standalone command for a separate cache and run
history, for example to fetch a new reference snapshot.

## Reading the results

Look under `YYYY-MM-DD/run-*/` in the output root. Each run preserves
earlier results. The automatic hooks reuse the latest complete run when the
raw path, original file inventory, sizes and modification times match and
all listed products exist.

- `SlitPlacement_YYYY-MM-DD` shows the night on one page. Individual
  `*_acquisition` plots use the same panels. Both have PDF and 300 dpi JPG
  versions. Grey scales are stretched independently for inspection.
- Blue lines mark the nominal slit edges about the measured centre. The
  cross marks the catalogue position and the open red circle marks the
  coordinate-wise median ZTF detection position when available. Marker
  sizes do not represent positional errors.
- Load a registered `*_open.fits`, `*_slit.fits` or optional `*_wide.fits`
  with its matching `.reg` in DS9. Only a central segment of each edge is
  drawn. Copies have corrected WCS and values over one million counts
  replaced by the median for display. Only the plotted through-slit panel
  has its sky profile subtracted.
- `measurements.csv` and `report.json` identify the raw science exposures
  and acquisition pair. Check all rows, including visits without figures.
  The signed `cross_as` is the perpendicular offset in arcsec, positive
  towards increasing detector row. The ZTF median takes precedence over
  the catalogue if present. Compare `catalog_cross_as`, `fit_cross_as`,
  `n_inside` and `n_ztf`. Counts describe coordinate scatter.

**INSIDE** and **OUTSIDE** refer to the projected position at acquisition.
They cannot establish transient flux fraction, source classification,
guiding during integration or contamination from seeing wings. Confirm
the extracted trace separately. **REVIEW** indicates an edge case, a
disagreement, a telescope-only position or an unconfirmed pointing shift.
**UNREGISTERED** shows detector images without sky markers.
**UNAVAILABLE** means there was no usable pair or processing failed.
Inspect the warnings for each visit.

## Measurements and limits

The matcher uses original FITS names, UTC ordering, TCSTGT and matching
GROUPID when present. It requires the final horizontal slit check less than
two hours before the spectrum, with matching aperture and pointing, and
an open image within ten minutes in the same unbinned detector window.
A fresh acquisition starts another visit. Only ALFOSC windows supporting
the central sky strips and a measurable slit are supported.

The pipeline corrects the subwindow reference pixel, propagates Gaia DR3
proper motions from 2016 where available, and fits a clipped affine
correction with at least six matches outside the central target. The
reported radial RMS is an in-sample residual. The slit WCS uses the
relative header pointing near the window centre. A separate shifted,
blurred fit of the open image through the measured transmission checks
that shift. The review thresholds are provisional. A shift disagreement
over 0.25 arcsec, proximity to an edge within the larger of 0.25 arcsec
and twice the Gaia RMS, or conflicting inclusion tests require inspection.

For ZTF identifiers the code reads the source and ZTF photometry with
magnitudes and coordinates from Fritz. If unavailable, it falls back to
the telescope catalogue coordinates (OBJRA in hours and OBJDEC in degrees).
Gaia DR3 and Legacy Surveys DR10 r queries use sky coordinates. Missing
DR10 coverage leaves the reference panel blank. The local nightly
`cache/` holds reference files and coordinates, including potentially
private collaboration data. Keep it local. No raw image or spectrum is
uploaded or modified.
