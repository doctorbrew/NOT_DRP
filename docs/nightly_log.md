# NOT/ALFOSC nightly reduction log

Open `QA/nightly/YYYY-MM-DD/index.html` locally. The observing date comes
from the raw folder, so an exposure after midnight stays with its night.
The overview lists science exposures and standards by UTC. Select a view
and jump to a target, or click a placement flag. Click a figure to enlarge
it and click again for native resolution. The nightly collages expand above
the individual targets.

## Opening the browser

On a local desktop, `create_datasets.py` opens the log after successful
dataset preparation so you can inspect acquisition and slit placement.
If you skip preparation, `reduce_checked.py` opens it after the first
successful science extraction. Both share a `.browser-opened` marker in
the nightly report directory. Later stages update the file on disk.
Reload the tab to see those changes.

Both commands accept `--open-log` to open again or `--no-open-log` to
skip opening for that invocation. Set `NOT_DRP_OPEN_LOG=0` for batch
reductions. Automatic opening is disabled over SSH, in CI and on Linux
without a display. A browser failure prints a warning and leaves the
reduction and log available.

To open an existing report, even when the raw files have moved, run

```bash
python scripts/nightly_log.py 2026-12-19 --open-only
```

Use `--output` if the dated reports are elsewhere. Use `--open` instead
of `--open-only` to rebuild from the reduction inputs and then open.

## Refreshing a log

NOT_DRP records outcomes for archive import, dataset preparation, standalone
acquisition QA, checked reductions, sensitivity generation, flux calibration,
coaddition and ASCII export. Use the standard dated directory and dataset names.
Dry runs and check-only operations do not update the log. A reporting error
prints a warning and preserves the command outcome. A failed operation may
leave earlier products on disk. Check the command history and timestamps.

Direct PypeIt and external commands do not call the report builder. After
running them, refresh from the project root with

```bash
python scripts/nightly_log.py 2026-12-19
```

For an archived reduction with its own raw, sci, QA, datasets and sens
directories, specify the reduction root and optionally a separate output
parent. For example, the reviewed 19 December archive and acquisition run
in this checkout were joined with

```bash
python scripts/nightly_log.py 2026-12-19 \
  --root ../notreduce/2026-12-19 --output QA/nightly \
  --acquisition-run QA/acquisition-validation/QA/acquisition/2026-12-19/run-20261220-162222-045780
```

Keep distinct reductions in separate output roots. The index and its
report.json describe the latest refresh. The events directory contains
individual command records from the instrumented scripts only. A rebuild
requires no network and does not run PypeIt, refit astrometry or change
the science files. The first generation of new spectral figures needs the
project plotting dependencies and LaTeX. Subsequent refreshes reuse plots.

## What to check

- Acquisition uses the latest dated run or the explicit run. Its raw path,
  file inventory, target and exposure membership must match. New runs
  include SHA-256 checksums of the saved figures. Missing or inconsistent
  evidence is flagged without switching to an older result. See
  [acquisition QA](acquisition.md) for the placement criteria.
- The HTML embeds the acquisition JPGs and PDFs without redrawing, cropping
  or re-encoding them as images. The log manifest records checksums of the
  embedded files. Other downloads, including FITS, DS9 regions, ASCII files,
  large extraction PDFs and PypeIt QA pages, use local relative links.
  Keep the original directory layout. The report can contain private data.
- The extraction table reports PypeIt trace metadata. Flux columns indicate
  their presence only. The 2D panels show DET01-SCIIMG and its difference
  from DET01-SKYMODEL, with independent stretches. Dashed blue curves on
  the first panel are extracted trace centres. The object profiles are the
  original PypeIt diagnostics. Standard response candidates are matched by
  UTC start time. Consult the individual FITS histories for actual usage.
- The builder matches spec1d and spec2d by raw filename, target, instrument,
  start time, grism and slit. Multiple candidates are flagged. For a OneSpec
  coadd the log checks the named spec1d inputs and trace extensions in HISTORY.
  Uncombined science exposures show the available optimal traces separately.
  The inspection range is 4000–9000 Å, with masks and positive inverse
  variance required. The FITS files retain their original wavelength range.
  The plots do not determine source identity or assess flux accuracy.
- The standard layout uses sci/DATE-*/ for extractions and the reduction
  root for coadds and ASCII exports. A recorded coaddition can also supply
  a different output path. Partial calibration copies in separate directories
  are not silently substituted. Unassociated telluric products require review.
