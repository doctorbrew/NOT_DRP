# NOT/ALFOSC Data Reduction Pipeline

This data reduction pipeline is set on top of [PypeIt](https://pypeit.readthedocs.io/en/develop/index.html). It was originally developed by [Tassio Schweyer](https://gitlab.com/welterde/pypeit_alfosc_env) and since then modified and expanded.

# Installation

Create the dedicated Python 3.11 / PypeIt 3.0.0 environment from the repository root:

```bash
conda env create -f environment.yml
conda activate not-drp
```

Alternatively, install `requirements.txt` in a Python 3.11 virtual environment.
The requirements include the script and notebook dependencies. Keep helper modules
in `scripts/`; copying them into a global Python installation is unnecessary.
The S/N, export and PyNOT plots use LaTeX and dvipng and write PDF and
300 dpi JPG pairs. Use `--no-plot` for ASCII export without TeX.

PypeIt 3.0 is the supported target for single-exposure coaddition and PCA telluric
correction. Keep older PypeIt environments for existing reductions; upgrading the
engine does not upgrade the data model of previously reduced FITS files.

# Usage

All commands need to be executed with the current working directory being in the top directory of this git repository (directory where this README is located).

## Prepare observations

Place a nightly ZIP in `raw/YYYY-MM-DD.zip` and run

```bash
python scripts/prepare_dataset.py 2020-07-07
```

The importer stages `A*.fits` from the dated `alfosc/` and `alfosc/calib/`
directories, writes a fixed-width `head.info` inventory and refuses to replace
an existing night. Add `--cleanup` to remove the ZIP only after every file
has been imported. For a manually retrieved night, put the original science
and calibration frames in `raw/YYYY-MM-DD/`.

```bash
python scripts/create_datasets.py 2020-07-07 --report lamps.json
```

Review the selected files in `datasets/`. The optional JSON report needs
a new filename and records selections, exclusions and failures by target.
An existing configuration is retained unless you specify `--overwrite`.
If a target fails, other datasets are kept and the command exits nonzero.
Repeat `--target NAME` to limit processing. Prefix standards with `STD-`.

- Original spectroscopic filenames must match FILENAME. Bias frames must
  match the detector window and binning. Lamps also need matching grism,
  slit and filters, within one degree and `--max-hours` (default 2) of
  **every** exposure in the block.
- Review missing flats before allowing setup-matched off-target flats.
  Use `--offset-flats` for science or `--standard-offset-flats` for standards.
  Each applies only when no local flats qualify. To allow older standard
  flats use `--standard-flat-hours 12`. Arc limits remain unchanged.
- For a separate crop use
  `python scripts/trim_image.py --bounds 60 450 10 1800 image.fits`.
  Bounds are zero-based, end-exclusive x and y intervals. This writes
  `image_trim.fits`, translates reference pixels and supported sections,
  and refuses unsupported geometry or an existing output. Keep original
  images for dataset preparation.

## Nightly reduction log

Open `QA/nightly/YYYY-MM-DD/index.html` and start with **Reduction Overview**.
Click a placement badge to inspect the acquisition or a frame in **Exposure
checks** to see its diagnostics. Expand the arrows for methods and file details.

| Section | What to check |
| --- | --- |
| Observing log | Match each target and standard to its UTC start, raw frame, slit, exposure time and airmass. |
| Issues | Expand the count to see failed steps, missing products and warnings about source identity. |
| Exposure checks | Compare arc RMS, [O I] sky offsets and the estimated slit loss at 5500 Å across exposures. |
| Source review | Open a nightly collage or jump to a target for its individual figures. |
| Acquisition | Compare the survey, open and through-slit images. Check the Fink median and catalogue position against the slit edges. |
| Spectra | Compare each exposure with the coadd and check synthetic g and r magnitudes against public ZTF photometry. |
| Telluric | Inspect the [atmospheric correction](docs/nightly_log.md#telluric-correction), transmission and O₂ and H₂O residuals per coadd. |
| Contamination | Inspect [point and extended light, cosmic-ray masks, repeat redshifts and Hα limits](docs/nightly_log.md#contamination-checks). |
| Emission lines | Check [line candidates](docs/nightly_log.md#emission-lines), [Hα wings and flash features](docs/nightly_log.md#halpha-wings-and-flash-features), [Hα along the slit](docs/nightly_log.md#trace-review), broad-base sensitivity, paired line widths, sky masks and fluxed 2D checks. |
| Extraction | Inspect the 2D spectrum before and after sky subtraction. Check trace positions, S/N, widths and coadd membership. |
| QC | Inspect sky line residuals, boxcar versus optimal fluxes and [slit losses](docs/nightly_log.md#slit-losses-at-the-observed-peak). The model uses the observed peak. The original spectrum is preserved. |
| Calibrations | Review the standard, zeropoints, response curve and throughput. Check FITS history for the response used. |
| Reduction archive | Find command outcomes, acquisition measurements, dataset files and the raw inventory. |
| Downloads | Retrieve FITS spectra and ASCII exports by blue wavelength cutoff. Check identity warnings before sharing. |

The header offers **Pearl** (default), **Eclipse** and **Jade**.
Figures keep their original colours. Download individual figures or nightly
collages as PDFs or 300 dpi JPGs. See [QC thresholds](docs/nightly_log.md#exposure-and-coadd-checks)
and [optional host extraction](docs/host_photometry.md).

On a local desktop, successful dataset preparation opens the
log once per night. If you start with `reduce_checked.py`, the first successful
science extraction opens it. Later steps update the file. Reload the tab to
see new products. Use `--no-open-log` to skip opening or `--open-log` to
open it again. To reopen a saved log without rebuilding it, run

```bash
python scripts/nightly_log.py 2026-12-19 --open-only
```

To rebuild offline from saved products, including after direct PypeIt commands, run

```bash
python scripts/nightly_log.py 2026-12-19
```

See [nightly logs](docs/nightly_log.md) for archived reductions, supported
layouts and file provenance.

### Host subtraction and absolute slit losses

Each nightly rebuild automatically attempts **host subtraction** for supported
ALFOSC Grism 4 exposures. Download the separate point-source FITS from the log.
Check the residual map and `VALID` mask before use. Poor placement, ambiguous
traces or an unreliable fit leave a reason in the exposure review.

**Absolute slit-loss correction is off by default.** To additionally divide the
host-subtracted spectrum and its statistical errors by the model transmission,
run

```bash
python scripts/nightly_log.py 2026-12-19 --absolute-slit-loss
```

For automatic refreshes during a reduction, set
`export NOT_DRP_ABSOLUTE_SLIT_LOSS=1` and unset it afterwards. This setting
applies to the reduction hooks. Standalone log builds use the CLI flag.
Neither product replaces the PypeIt extraction, coadd or upload input.
See [selection and uncertainties](docs/nightly_log.md#automatic-point-source-spectra).

## Check acquisition and slit placement

`create_datasets.py` automatically plots ALFOSC science acquisitions before
lamp selection. `reduce_checked.py` also runs the check for science datasets
and reuses complete results for unchanged raw files. Inspect the printed
status and `QA/acquisition/YYYY-MM-DD/run-*/SlitPlacement_YYYY-MM-DD.pdf`
before assigning a spectrum to a transient. An **OUTSIDE** warning can
coexist with a successful extraction of a bright galaxy.

The check uses public Fink ZTF detections for the transient centroid,
an optional TNS catalogue cross-check, Gaia DR3 for registration and
Legacy Surveys for the reference image. No Fritz token is needed for QA.
Use `--offline` to restrict acquisition QA to local data or `--no-acquisition`
to skip it. The check is advisory and does not change the reduction.
For previous nights, regenerate just the plots with

```bash
python scripts/acquisition.py raw/2026-12-19
```

See [acquisition QA](docs/acquisition.md) for the selection rules, output
files and limitations. The plots use the same LaTeX setup as other diagnostics.

## Reducing all datasets

> run_pypeit datasets/2020-07-07-STD-SP2209+178.pypeit

(same for each dataset)

If you want to process multiple data sets at ones do 

>ls datasets/2020-07-07-*.pypeit | xargs -P 8 -n 1 run_pypeit

The parameter `P` controls the number of parallel sessions.

For positive-continuum ALFOSC Grism 4 spectra, use the checked reduction
with an expected spatial position measured from the frame. For example, for
a trace near pixel 249 in a fresh reduction directory, run

```bash
python scripts/reduce_checked.py datasets/2020-07-07-STD-SP2209+178.pypeit --spat 249
```

This opt-in PypeIt 3.0.0 preset writes a sibling `.sky.pypeit` file with
1.0-pixel sky B-spline spacing for `-STD-` datasets and 0.6 for science.
The input file stays intact. The command
checks every science row against the spec1d FILENAME headers and requires
one trace per exposure within `--radius` (default 4 pixels). An exit code
of zero from PypeIt alone cannot establish that extraction succeeded.
Use `--check-only` on an existing dataset to check its outputs without running
PypeIt. For other setups or source types, inspect the extraction directly
with the standard PypeIt workflow.

For a controlled comparison, vary `--boxcar-radius` (1.5 or 2.5 arcsec)
and `--sky-spacing` (0.6, 0.8 or 1.0 pixel) separately. The boxcar radius
is distinct from the spatial matching tolerance `--radius`. Keep the same
masters, standard and trace, use a fresh directory per run, and compare OPT,
BOX, 2D sky residuals and the spatial profile. The default boxcar radius
comes from PypeIt. A better match to an archive alone does not establish
a better extraction.

For centred science targets, a failed automatic extraction can trigger
**one sky retry**. This applies to unbinned, single-slit 500-column windows
with a nonpositive median S/N, excessive negative pixels, or a missing 1D
spectrum with less than 20% sky support in the final captured pass.
Standards, manual settings, `--check-only` and `--no-sky-retry` bypass it.

The retry uses a 2.5″ boxcar radius and 0.6 px spacing. It starts with
8–42% and 58–92% of the slit, excludes 30–70% if a trace is missing, and
trims around other extracted traces. It requires at least 15% remaining
on each side. The first products stay in the hidden sibling
`.<dataset>-first`. A failed retry restores the first products and keeps
any failed trial in `.<dataset>-failed-retry`. The nightly log flags a
recovery and the selected regions are saved in
`reduction-evidence/sky-retry.json`. Inspect the sky, spatial profile
and red flux before using a recovery. Extended sources can contaminate
both bands even when the extraction passes.

For manual review, use a fresh directory and try `--sky-spacing 1.0`
or supply measured clear slit percentages with `--sky-regions`.

The checks require increasing optimal wavelengths, positive median S/N,
at least 90% usable samples within 4000–9000 Å and coverage of at least
45 of 50 intervals of 100 Å. They flag more than 10% of usable optical
samples below −5σ, even with a positive median. Bright standards also
require median S/N above 10 and a median absolute sky to object count
ratio of at most 10%. These provisional checks assume a positive continuum.

Notes:
* The wavelength calibration is in [vacuum](https://pypeit.readthedocs.io/en/release/calibrations/wave_calib.html).
* Review the lamp report before permitting offset flats. Keep arcs local to the target because instrument flexure can shift the wavelength solution.
* From the PypeIt Manual: 
  >Whenever you upgrade PypeIt, beware that this may include changes to the output file data models. These changes are not required to be backwards-compatible, meaning that, e.g., pypeit_show_2dspec may fault when trying to view spec2d* files produced with your existing PypeIt version after upgrading to a new version. The best approach is to always re-reduce data you’re still working with anytime you update PypeIt.

## Creating sensitivity function

Select the exact name following `DAY-STD-` or omit `--standard` to process
every reduced standard from that night.

```bash
python scripts/create_sensfunc.py 2020-07-07 --standard SP2209+178
```

The generator stages each candidate separately, checks its setup, time,
slit and response grid, and publishes it as `sens/MJD-spec1d_….fits`.
For ALFOSC Grism 4, the response wavelength array must identify a unique
standard trace passing the extraction checks above. Generation and flux
calibration share the response checks below. Even with `--overwrite`,
a failed fit or rejected candidate leaves the previous response intact.
Older responses with no model report that the residual check was skipped.

If you want to inspect the sensitivity function at a later stage do

> scripts/plot_sens.py sens/59038.2281.fits

Notes:
* Inspect the flux calibration very carefully. The regions at ~4000 Å and >9000 Å can be challenging. To tweak the flux calibration, modify the options `polyorder`, `hydrogen_mask_wid` in `etc/sensfunc.par`.

## Flux calibrating spectra

Tested with PypeIt 3.0.0. Preview selection with `--dry-run`. Automatic selection requires exactly
one compatible response per frame. If several pass, choose a reviewed
file with `--sensfile`. This still checks setup, age, coverage and quality.
For example, replace the example paths with your own.

```bash
python scripts/apply_fluxcal.py --dry-run --sensfile sens/standard.fits sci/target/spec1d*.fits
python scripts/apply_fluxcal.py --sensfile sens/standard.fits sci/target/spec1d*.fits
```

By default PypeIt fluxes spec1d files in place. Keep uncalibrated copies. Response
checks require matching PYP_SPEC, DISPNAME and BINNING, DATE-OBS within
`--max-hours` (default 12), and an ALFOSC standard slit at least as wide as
the science slit. By default, every wavelength above 1 Å, including masked
pixels from OPT and BOX, must fit the response grid because PypeIt 3
evaluates them. Review grid extremes and extrapolated response ends manually.

Automatic matching checks headers and one increasing sensitivity grid.
Grism 4 responses require positive optical zeropoints, usable standard
coverage and, when available, a 90th percentile absolute fractional
standard/model residual of at most 10%. Review standards individually.

For a reviewed ALFOSC Grism 4 response with incomplete coverage, use
`--partial-dir` to write calibrated copies in a **new directory**. The
explicit standard, slit, setup, age and quality checks still apply.

```bash
python scripts/apply_fluxcal.py --partial-dir reviewed --sensfile sens/standard.fits sci/target/spec1d*.fits
```

Only staged copies use a temporary wavelength sentinel. The published copies
retain the input wavelengths and counts. Unsupported pixels have false masks
and zero flux inverse variance. Never interpret their placeholder zeros as
measurements. Read SENSBLUE and SENSRED for the response limits, and
OPTWMIN, OPTWMAX and OPTNOUT (or BOX equivalents) for each trace. Require
the extraction mask and positive finite flux inverse variance even inside
those bounds. Fully covered extractions preserve the native PypeIt mask
to avoid changing subsequent coadd grids. No extrapolation is enabled.

## Inspecting spectra

> pypeit_show_1dspec sci/*/spec1d_ALDg070110-ZTF20abfehpe_ALFOSC_2020Jul08T000441.463.fits --flux

To plot SNR over wavelength for a spec
> scripts/plot_snr.py sci/*/spec1d_ALDg070088-ZTF18acqugen_ALFOSC_2020Jul07T221416.630.fits

Notes:
* For `plot_snr.py`, use `--objid` to select the FITS extension (default: 1).


Each newly calibrated spectrum records the response filename, SHA-256,
observation date and age. The nightly log flags a missing or changed response
and separations over 12 hours. For a discrepancy with an older reduction,
[compare counts and sensitivity separately](docs/nightly_log.md#calibration-controls).

## Combining spectra

> scripts/combine_spectra.py -o ztf20aau_combine.fits sci/2020-07-07-ZTF20aauoktk/spec1d_ALDg07009*.fits

Will combine the spec1d frames into the destination file specified with `-o`

One input exposure is also accepted with PypeIt 3.0. It follows PypeIt's normal
coadd path and produces its standard output format, including pixel masks.
`scripts/combinenew_spectra.py` is a compatibility entry point to the same command.
PypeIt 1.14 rejects single-exposure coaddition and is not supported for that path.

For multiple traces, supply `--objid` with a zero-based catalogue index or exact name. Check that the choice refers to the same target in every exposure.

Use the option `--overwrite` if you want to overwrite the previous instance.

For local ALFOSC Grism 4 validation with PypeIt 3.0.0, use explicit trace
names from each catalogue to inspect rejection cycles.

```bash
python scripts/coadd_qc.py --input first.fits SPAT0248-SLIT0250-DET01 \
  --input second.fits SPAT0249-SLIT0250-DET01 --report masks.json
```

The report follows the default mask updates until a repeat or 20 passes,
including oscillating input wavelengths and zero-based pixel indices.

By default the command writes only a new JSON report. It leaves the spectra and
coaddition settings unchanged. Use flux-calibrated optimal extractions
of the same target and setup. The stock replay follows the PypeIt 3.0.0
defaults beyond the normal five passes to diagnose the rejection masks.
A single input reports `single`. A repeated, unchanged mask gives `stable`,
a longer repetition gives `cycle`, and no repetition within 20 passes gives
`limit`. Exposure numbers follow the input order starting at one. Inspect
the affected wavelengths in the individual spectra before measuring lines.

For multi-exposure ALFOSC Grism 4 coadds the default command also saves
`<output>.rejection.json`. The nightly log checks its input and coadd hashes
and highlights cycles or a pass limit. This replay can extend beyond the
number of iterations used to write the FITS.

When the spatial IDs differ, repeat `--trace` once per input in file order,
using the full IDs from each catalogue. Omit `--objid` in this mode.
For a confirmed cycle, create a separate coadd for comparison.

```bash
python scripts/combine_spectra.py --recover-cycles --no-telluric \
  -o reviewed_combine.fits first.fits second.fits
```

For two inputs, add `--spike-guard` to this recovery command to test isolated
spikes. Inspect narrow emission in both individual spectra before adopting
the result. The guard is experimental and disabled by default.

This opt-in path uses measured stack wavelengths and permanent rejection
only after a repeated mask cycle. Stable inputs use the usual PypeIt command.
A replay that reaches 20 passes without repeating stops for review.
Check the FITS header for `REJPER` (cycle length), `REJPASS` (recovery
passes), `REJCYCLE` and `REJFINAL` (JSON lists of exposure number and
pixel index for cycling and finally rejected pixels). Examine changes
against the native traces before using the result. The usual telluric step
can run on the recovered coadd when you omit `--no-telluric`.

Add `--experimental` to compare measured stack wavelengths and permanent
rejection against the stock masks in the JSON report. With exactly two
inputs, `--spike-guard` also tests isolated positive spikes. A spike must
exceed a uniquely matched peer by five combined errors and its local
neighbours by six single-pixel errors. Inspect the affected wavelengths,
especially around narrow lines. Convergence alone does not establish accuracy.

Use `--experimental-output trial.fits` to request a new diagnostic file.
For multiple exposures it requires a stable trial. For one trace it keeps
the native sampling without rejection. Either trial option enables the
experiment. These files carry `QAONLY` and are excluded from nightly science
products and ASCII export. The production combination command is unchanged.

Compare a flux-calibrated coadd with independent ZTF photometry using the [photometry quality checks](docs/photometry_qc.md).

## Telluric correction

After each flux-calibrated ALFOSC coadd, `combine_spectra.py` runs PypeIt 3
with [the PCA configuration](telluric_ALFOSC.par). The first fit may download
the model. Use `--no-telluric` to skip this step. If a fit fails, the original
coadd remains usable. The original is the default for ASCII and photometry.

To fit an existing coadd and rebuild its log without repeating the reduction,
run this command from the reduction root.

```bash
python scripts/telluric_correction.py ZTF26acmksep_combine.fits --day 2026-12-19
```

The fit stops when rejection stabilizes or after 12 cycles. Use `--maxiter`
to change the limit for a single refit.
Open **Telluric** to compare the original and corrected spectra. The correction
applies only at 6000–9000 Å. Each fit saves the model, corrected FITS, settings
and log in its own directory under `telluric/<coadd filename>/`. After reviewing
the [checks and limitations](docs/nightly_log.md#telluric-correction), request
separate corrected ASCII files with

```bash
python scripts/convert_spec1d.py ZTF26acmksep_combine.fits \
  datasets/2026-12-19-ZTF26acmksep.sky.pypeit --telluric --no-plot
```

The export requires a current fit that passes the checks and confirmed
in-slit placement for every contributing exposure.

## Converting to ASCII

> scripts/convert_spec1d.py sci/2020-07-07-ZTF20aauoktk/spec1d_ALDg07009.fits datasets/2020-07-07-ZTF20aauoktk.pypeit

Will create five text files `spec1d_ALDg07009_*.ascii` with different cut-offs in the blue. The default values are 3000, 3250, 3500, 3850 and 4000 Å. The last value can be tweaked with the keyword `--wlen-min`. Rows are sorted by wavelength, bad pixels are excluded, and uncertainties are computed from inverse variance. The text files contain observation metadata. The PDF and JPG show the full extraction and a separate inspection window from the chosen cutoff to 9000 Å when available.

The routine has two optional arguments `--obs-name` and `--red-name` to specify who performed the observations and who reduced the data. Write the name or list of names in quotation marks, e.g., `"John Doe"` or `"Jane Doe, John Doe"`.

For extractions, keep the companion catalogue and select a name or zero-based
index with `--objid` if ambiguous. For a coadd, keep the original spec1d files
in the configured science directory. A legacy external telluric correction that lost its
history requires `--coadd-parent combined.fits`. Only documented ALFOSC
single-frame extractions and recognizable OneSpec histories are supported.
The first exposure sets EXPTIME. INTTIME sums contributing exposures.
NCOMBINE counts those exposures. No per-pixel effective exposure is implied.

## Upload to Fritz

ASCII exports record the requested target, raw inputs, placement, trace IDs
and available calibration hashes. Outside-slit or mixed exposures are labelled
`UNIDENTIFIED` and blocked by the upload helpers. Ambiguous, legacy and alias
uploads require explicit review of the individual destination and file.

Launch `jupyter lab` from the repository root in the `not-drp` environment and
open `upload_fritz_avinash.ipynb`. Set the data directory, observing date, target,
and file index. Use `fritz_object_name` if the Fritz/ZTF identifier differs from
the name recorded in the spectrum. The `NEW` and `diffTNSZTF` variants are retained
for existing workflows; the main notebook includes their group lookup and alias
handling. `scripts/upload_fritz_pynot.ipynb` is for spectra reduced with PyNOT.

Authentication reads `os.environ["FRITZ_TOKEN"]`. Make that environment variable
available before starting Jupyter; never paste credentials into notebook cells.
The selected file supplies both upload contents and metadata. Both `KEY=value`
and `KEY: value` metadata formats are accepted. Set `extra_group_ids`, `observer_ids` and `reducer_ids` in the setup cell. Only current groups are included by default. Inspect the recipient groups and
attribution before confirming an upload. Notebook outputs are cleared in the
repository; clear them again before committing executed notebooks.

For PyNOT, choose one object extension per exposure in `inputs`. The
notebook checks target and setup, prefers the selected extension’s metadata
and sums the exposure times. It respects bad-pixel masks, interpolates onto
the first wavelength grid and fits relative scales over 4000–9000 Å.
Review the scaled inputs and combined spectrum before upload. The reported
errors omit scale uncertainty and covariance between interpolated bins.

Notes:
* If you want to upload a host spectrum, change the keyword `type` from to `source` to `host` the `data` dictionary.
  
# Photometry

Use [PyNOT](https://github.com/jkrogager/PyNOT) for that. I still need to write the documentation for doing aperture photometry and image subtraction.

The experimental offline `phot_*` scripts have not been imported into the
supported spectroscopy workflow. The LRIS helpers remain legacy code.

## Development checks

```bash
python -B -m unittest discover -s tests -v
```

The focused checks use synthetic spectra and mocked Fink, TNS and Fritz requests. They do not
reduce observing data, fit tellurics, generate plots, or upload spectra.

See [multi-night validation](validation/README.md) for real-data and injection checks.

See [CHANGELOG.md](CHANGELOG.md) for the imported changes and the
[audit status and illustrations](docs/audit/README.md) for the original findings. The changelog records subsequent fixes.
