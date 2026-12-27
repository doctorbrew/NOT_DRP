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
raw path, original file inventory, sizes, modification times, reference
policy and broker snapshot hashes match and all listed products exist.

- `SlitPlacement_YYYY-MM-DD` shows the night on one page. Individual
  `*_acquisition` plots use the same panels. Both have PDF and 300 dpi JPG
  versions. Grey scales are stretched independently for inspection.
- Blue lines mark the nominal slit edges about the measured centre. The
  cross marks the TNS or telescope catalogue position and the open red
  circle marks the coordinate-wise median Fink ZTF position. Marker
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

If the initial fit fails, a second search includes fainter peaks (3.5σ)
and offsets up to 220 pixels. It retains the six-star minimum and 0.2″
radial RMS limit. It rejects high-leverage stars and solutions with
leave-one-out RMS above one pixel. A final option transfers the WCS
from the preceding Gaia-registered wide frame using a translation only.
It requires six reciprocal image matches, three direct Gaia checks,
combined RMS ≤0.2″ and agreement within 0.2″. A transfer always yields
**REVIEW**. It cannot certify placement or supply slit losses.

When the ESA Gaia request fails, the online lookup retries the same
0.09° Gaia DR3 cone at Heidelberg's GAVO service and checks its bounds.
Offline runs continue to require cached data.

## Public centroid and catalogue cross-check

For exact ZTF names the pipeline queries the
[Fink object API](https://doc.ztf.fink-broker.org/services/search/objectid/).
It uses valid public alerts (program 1) with positive difference flux in
g, r or i. Each candidate ID contributes once. Require finite coordinates,
0 < PSF magnitude < 90 and 0 < magnitude error < 1 mag. Upper limits,
negative differences and forced positions are excluded. The median gives
each alert equal weight, unwrapping RA around the catalogue before taking
the two coordinate medians. It uses the full cached history. The field
`centroid_source` identifies the adopted position and `position_source`
identifies the catalogue cross. The [slit-loss calculation](nightly_log.md#slit-losses-at-the-observed-peak)
still locates the observed peak from the actual acquisition images.

TNS supplies an object position and name when a ZTF alias matches
uniquely or the target is named AT/SN. Online TNS queries use the existing
`TNS_BOT_ID`, `TNS_BOT_NAME` and `TNS_API_KEY` environment variables.
Fink works without them. If TNS is unavailable, the cross uses OBJRA in
hours and OBJDEC in degrees. If Fink is unavailable, the catalogue
position is used on its own. A telescope position alone or a single
Fink alert without TNS confirmation requires review. Conflicting slit
inclusion also requires review.

Each run keeps copies of the reference snapshots and their SHA-256
hashes. Old Fritz positions are ignored on regeneration. To update the
centroid after refreshing photometry, rerun acquisition QA and rebuild
the log with that acquisition run. An existing run stays immutable.

Gaia DR3 and Legacy Surveys DR10 r queries use sky coordinates. Missing
DR10 coverage leaves the reference panel blank. The local nightly
`cache/` holds reference files and coordinates, including potentially
private collaboration data. Keep it local. No raw image or spectrum is
uploaded or modified.
