# NOT/ALFOSC Data Reduction Pipeline

NOT_DRP uses [PypeIt](https://pypeit.readthedocs.io/) to turn raw ALFOSC
long-slit exposures from the Nordic Optical Telescope into flux-calibrated
spectra. The local [nightly log](#nightly-reduction-log) shows where the
target fell on the slit, which traces entered the coadd and how the
calibration and sky subtraction affected the spectrum.

The checked extraction workflow below is for **Grism 4 spectra with a positive
continuum**. For other setups or source types, use [direct PypeIt
reduction](#direct-pypeit-reduction) and inspect the extraction yourself.
The pipeline builds on [Tassio Schweyer's original ALFOSC environment](https://gitlab.com/welterde/pypeit_alfosc_env).

[Quick start](#quick-start) · [Reduction options](#reduction-options) ·
[Nightly log](#nightly-reduction-log) · [Fritz upload](#upload-to-fritz) ·
[Tests](#running-the-tests)

## Repository layout

| Location | Contents |
| --- | --- |
| [scripts/](scripts/) | Reduction commands, acquisition checks, nightly reports and upload helpers |
| [etc/sensfunc.par](etc/sensfunc.par), [telluric_ALFOSC.par](telluric_ALFOSC.par) | Standard-star and telluric fit settings |
| `raw/` | Nightly ZIP archives, original FITS frames and imported inventories |
| `datasets/` | One PypeIt configuration per night and target, including standards |
| `calibs/`, `sci/` | PypeIt calibrations, 1D and 2D spectra, trace catalogues and extraction evidence |
| `sens/` | Validated sensitivity functions and diagnostic PDFs |
| `QA/` | PypeIt diagnostics, acquisition runs, cached references and nightly logs |
| [docs/](docs/) | Observing checks, methods, limitations and the [original audit](docs/audit/README.md) |
| [tests/](tests/), [validation/](validation/README.md) | Offline unit tests and separate multi-night validation with observing data |

## Pipeline

```text
Raw FITS → per-target .pypeit files → extraction

Standard spectrum → sensitivity function ─┐
Science spectra ──────────────────────────┴→ flux calibration → coadd

Coadd ─┬→ ASCII exports
       └→ telluric fit → corrected FITS → optional corrected ASCII
```

The examples write the coadd and ordinary ASCII exports in the repository
root. Telluric fits go under `telluric/` beside the coadd. Keep the directory
layout intact so the log and exporter can find the contributing exposures.

## Quick start

Run the commands from the **repository root** in the same shell. The example
uses the 2024-12-07 target and standard from [the validation set](validation/controls.json).
Supply your own data and substitute your observing date, names and measured
trace positions. Exposures after midnight belong to the same observing night.

### 1. Set up the environment

```bash
conda env create -f environment.yml
conda activate not-drp
python scripts/create_datasets.py --help
```

The [Conda environment](environment.yml) selects Python 3.11 and installs
[the dependencies](requirements.txt), including PypeIt 3.0.0 and JupyterLab.
In an existing Python 3.11 virtual environment, use
`python -m pip install -r requirements.txt`. Keep older environments available
for archived spectra because PypeIt FITS data models can change between versions.

Install LaTeX and `dvipng` for acquisition, nightly, S/N and export figures
(PDF and 300 dpi JPG). The ASCII export command accepts `--no-plot` to skip
its own figures.

### 2. Import the night and select calibrations

Place the archive at `raw/2024-12-07.zip`. If you already have the original
FITS files, put the science, standard, lamp, bias and acquisition frames
directly in `raw/2024-12-07/` and skip the `prepare_dataset.py` command.

```bash
day=2024-12-07
target=ZTF24aapvieu
standard=SP1045+378
dataset="datasets/${day}-${target}.pypeit"
science="sci/${day}-${target}"
coadd="${target}_combine.fits"

python scripts/prepare_dataset.py "$day"
python scripts/create_datasets.py "$day" --target "$target" --target "STD-$standard" \
  --report "QA/${day}-lamps.json"
```

To prepare the whole night, omit both `--target` options. Review the lamp
selections in `QA/2024-12-07-lamps.json` and the generated
`.pypeit` files in `datasets/`. Open `QA/nightly/2024-12-07/index.html`
and check **Acquisition** before assigning a spectrum to the transient.
An **OUTSIDE** warning can accompany a strong galaxy trace. See
[lamp selection](#lamp-selection) and [slit placement](#slit-placement)
if a target is rejected or its position is uncertain.

### 3. Extract the standard and science spectra

Measure the expected spatial position for each dataset independently. The
example uses pixel 249 for both. Start with fresh science directories.

```bash
python scripts/reduce_checked.py "datasets/${day}-STD-${standard}.pypeit" --spat 249
python scripts/reduce_checked.py "$dataset" --spat 249
```

Check the printed raw filenames, trace IDs and median S/N against **Extraction**
in the log. Inspect the 2D sky subtraction and spatial profiles. Keep each
`spec1d*.txt` catalogue alongside its `spec1d*.fits` file for trace selection.

### 4. Calibrate the flux

```bash
python scripts/create_sensfunc.py "$day" --standard "$standard"
python scripts/apply_fluxcal.py --dry-run "$science"/spec1d*.fits
```

Inspect the response in **Calibrations** and confirm the dry run lists the
intended standard for every exposure. If several responses qualify, add the
same [`--sensfile`](#response-selection-and-partial-coverage) to both the dry
run and the calibration command below.

**Flux calibration modifies the input FITS files in place.** Save uncalibrated
copies outside the science directory before continuing.

```bash
python scripts/apply_fluxcal.py "$science"/spec1d*.fits
```

### 5. Combine the exposures and export ASCII

Confirm that every input belongs to the same target and setup. This example
has one trace per exposure. For crowded fields, [select the trace in each
catalogue](#trace-selection) before combining. The first telluric fit may
download a model. Add `--no-telluric` to skip the fit.

```bash
python scripts/combine_spectra.py -o "$coadd" "$science"/spec1d*.fits
```

Compare the inputs and coadd in **Spectra**. Inspect any [rejection
cycle](#coadd-rejection) and review the separate [telluric fit](#telluric-correction).
Check the [observer and reducer names](#ascii-files-and-provenance) before
exporting the original coadd.

```bash
python scripts/convert_spec1d.py "$coadd" "$dataset" --no-plot
```

The example produces `ZTF24aapvieu_combine.fits` and five ASCII files, from
`ZTF24aapvieu_combine_3000.ascii` to `ZTF24aapvieu_combine_4000.ascii`.
Check the [export metadata](#ascii-files-and-provenance) and source identity
before sharing a file.

## Reduction options

The commands below reuse the shell variables from the [quick start](#quick-start).

### Lamp selection

The importer reads `A*.fits` from the archive's dated `alfosc/` and
`alfosc/calib/` directories, writes a fixed-width `head.info` inventory and
refuses to replace an existing night. With `--cleanup` it removes the ZIP
only if every file was imported. Keep the original names matching `FILENAME`.

Each standard has the prefix `STD-` in the dataset name. The optional JSON
report needs a fresh filename. If any target fails, the command exits nonzero
and keeps successful datasets. Existing configurations stay in place unless
you pass `--overwrite`. Check the report for rejected or retained configurations
before using files from a previous run.

- Biases must match the detector window and binning. Arcs and flats must
  also match the grism, slit and filters and fall within 1° and two hours
  of **every** exposure in the block. Change the time limit with `--max-hours`.
- If no local flats qualify, review the exclusions before using
  `--offset-flats` for science or `--standard-offset-flats` for standards.
  Use `--standard-flat-hours 12` to extend only the standard flat window.
  Arcs stay local because instrument flexure can shift the wavelength solution.

For a separate crop, pass `--bounds 60 450 10 1800` and the input filenames
to [trim_image.py](scripts/trim_image.py). Bounds are zero-based, end-exclusive
x and y intervals. The command writes `*_trim.fits`, updates reference pixels
and supported detector sections, and refuses unsupported geometry or an
existing output. Use originals for reduction.

### Slit placement

Dataset preparation and checked science extraction run [acquisition
QA](docs/acquisition.md) automatically. They can reuse a complete run for
unchanged inputs. Compare the open and through-slit images with the survey
reference in the log or in
`QA/acquisition/YYYY-MM-DD/run-*/SlitPlacement_YYYY-MM-DD.pdf`.

The check uses Gaia DR3 for registration, Legacy Surveys for the reference
image, public Fink ZTF positions and an optional TNS cross-check. It needs no
Fritz token. **INSIDE** describes the projected position at acquisition.
Confirm the extracted trace separately. Placement warnings do not stop PypeIt.

Use `--offline` to restrict acquisition queries to cached data or
`--no-acquisition` to skip the check. PypeIt may still download calibration
files. To repeat acquisition QA independently, run
`python scripts/acquisition.py "raw/$day"`.

### Extraction checks and sky retries

`reduce_checked.py` writes a sibling `.sky.pypeit` configuration and preserves
the original. The default sky B-spline spacing is 1.0 pixel for standards and
0.6 pixel for science. To verify existing products without running PypeIt,
use `python scripts/reduce_checked.py "$dataset" --spat 249 --check-only`.

The [extraction checks](scripts/alfosc_qc.py) match every science row to a
`spec1d` header by `FILENAME` and require exactly one trace within `--radius`
(default 4 spatial pixels) of `--spat`.

| Check | Provisional requirement |
| --- | --- |
| Optimal extraction | Increasing vacuum wavelengths and positive median S/N |
| 4000–9000 Å coverage | At least 90% usable samples and at least 45 of 50 intervals of 100 Å populated |
| Negative excursions | At most 10% of usable optical samples below −5σ |
| Bright standards | Median S/N above 10 and median absolute sky counts at most 10% of median object counts |

A centred, unbinned, single-slit science exposure in a 500-column window
can trigger **one automatic sky retry** for nonpositive median S/N, excessive
negative pixels or a missing 1D extraction with less than 20% sky support in
the last captured pass. Standards, manual settings, `--check-only` and
`--no-sky-retry` bypass the retry.

The [retry](scripts/sky_retry.py) uses a 2.5″ boxcar radius and 0.6 pixel
spacing. It starts with 8–42% and 58–92% of the slit, excludes the central
40% for a missing trace and trims around other traces. At least 15% must
remain on each side. Inspect `reduction-evidence/sky-retry.json`, the sky,
the spatial profile and the red flux. Extended light can affect both bands.
The first products stay in `.<dataset>-first` on success. A failed retry
restores them and saves any failed trial in `.<dataset>-failed-retry`.

For manual comparisons, vary one of `--sky-spacing` (0.6, 0.8 or 1.0 pixel),
`--boxcar-radius` (1.5 or 2.5 arcsec) or `--sky-regions` (clear slit ranges
in percent, e.g. `5:42,58:95`) at a time. Use fresh output directories and
keep the masters, standard and trace fixed. Compare optimal and boxcar fluxes
with the 2D residuals. See [trace trials](docs/nightly_log.md#optional-trace-trials)
for additional diagnostics, including failed extractions.

### Direct PypeIt reduction

To run step 3 directly with PypeIt, use `run_pypeit "$dataset"` on a reviewed
configuration. For a parallel batch, list the original configurations explicitly
to exclude generated sky and retry files. Set `-P` to the number of concurrent
reductions.

```bash
printf '%s\0' "datasets/${day}-STD-${standard}.pypeit" "$dataset" | xargs -0 -P 2 -n 1 run_pypeit
```

Direct PypeIt commands bypass the acquisition and extraction checks and
the nightly log hooks. Inspect each output and [rebuild the log](#nightly-reduction-log).

### Response selection and partial coverage

`create_sensfunc.py` takes the exact name after `YYYY-MM-DD-STD-`. Omit
`--standard` to process all reduced standards for the night. The command
stages each fit and checks its setup, time, slit and response grid before
publishing `sens/MJD-spec1d_*.fits`. For Grism 4 the grid must identify one
standard trace passing the extraction checks. Even with `--overwrite`, a
failed fit leaves the existing response intact.

Inspect the zeropoints, calibrated standard and throughput, especially near
4000 Å and beyond 9000 Å. The fit settings include `polyorder` and
`hydrogen_mask_wid` in [etc/sensfunc.par](etc/sensfunc.par).
Automatic calibration requires **one compatible response per frame**.

- `PYP_SPEC`, `DISPNAME` and `BINNING` must match. The standard slit must be
  at least as wide as the science slit. The default `--max-hours` is 12.
- The increasing response grid must cover every optimal and boxcar
  wavelength above 1 Å, including masked pixels that PypeIt evaluates.
- Grism 4 requires positive optical zeropoints and usable standard coverage.
  When a model is present, the 90th percentile of the absolute fractional
  residual must be at most 10%. Older responses without a model skip this test.

To select a reviewed file explicitly, use its full path. Keep `--sensfile`
when removing `--dry-run` to apply the calibration. The same checks apply.

```bash
response=sens/60652.1412485-spec1d_ALHl070347-SP1045+378_ALFOSC_20241208T032323.873.fits
python scripts/plot_sens.py "$response"
python scripts/apply_fluxcal.py --dry-run --sensfile "$response" "$science"/spec1d*.fits
```

For incomplete Grism 4 coverage, add `--partial-dir reviewed` with an explicit
`--sensfile` to calibrate **copies in a new directory**. The copies preserve
wavelengths and counts. Unsupported pixels have false masks and zero flux
inverse variance. Use the extraction mask and positive finite flux inverse
variance even within `SENSBLUE` and `SENSRED`. Check `OPTWMIN`, `OPTWMAX` and
`OPTNOUT` or their boxcar equivalents for each trace. The log continues to
look in the configured science directory.

Calibrated files record the response filename, SHA-256, observation date
and separation in hours. The log flags missing or changed responses and
separations over 12 hours. For discrepancies with an older reduction,
[compare counts and sensitivity separately](docs/nightly_log.md#calibration-controls).

### Trace selection

Inspect the `name` column in each `spec1d*.txt` catalogue. Verify the spatial
position in the 2D spectrum even when only one trace is present. For the
example's two exposures, the same source has different trace IDs.

```bash
first="$science/spec1d_ALHl070376-${target}_ALFOSC_20241208T052541.210.fits"
second="$science/spec1d_ALHl070377-${target}_ALFOSC_20241208T055051.539.fits"
pypeit_show_1dspec "$first" --flux
python scripts/plot_snr.py "$first" --objid 1
```

| Command | How to select a trace |
| --- | --- |
| `plot_snr.py` | `--objid` is the FITS extension number, default 1. |
| `convert_spec1d.py` on an extraction | `--objid` takes an exact catalogue name or **zero-based** row index. |
| `combine_spectra.py` | Use `--objid` when the same name or index applies to all inputs. Otherwise supply one exact `--trace` per input in file order and omit `--objid`. |

To use the two trace IDs explicitly, replace the coadd command in step 5
with the following command.

```bash
python scripts/combine_spectra.py -o "$coadd" \
  --trace SPAT0248-SLIT0250-DET01 --trace SPAT0249-SLIT0250-DET01 \
  "$first" "$second"
```

PypeIt 3.0.0 also accepts a single exposure and writes a standard OneSpec
with pixel masks. The [older command](scripts/combinenew_spectra.py) calls
the same implementation. Use `--overwrite` only to replace an existing coadd.

### Coadd rejection

For multi-exposure Grism 4 coadds, `combine_spectra.py` attempts to save
`<output>.rejection.json`. The nightly log checks the input and coadd hashes.
The diagnostic replays rejection for up to 20 passes, which can extend beyond
the iterations used to write the FITS. To inspect the two exposures from
[trace selection](#trace-selection) separately, choose a fresh report filename.

```bash
python scripts/coadd_qc.py --input "$first" SPAT0248-SLIT0250-DET01 \
  --input "$second" SPAT0249-SLIT0250-DET01 --report "QA/${day}-masks.json"
```

The report labels one input `single`, an unchanged mask `stable`, a repeating
sequence `cycle` and no repeat within 20 passes `limit`. Inspect the affected
wavelengths in each exposure before measuring lines. Exposure numbers start
at one and pixel indices at zero.

For a confirmed cycle, make a **separate comparison coadd** with measured
stack wavelengths and permanent rejection. Stable inputs use the usual PypeIt
path. A replay that reaches the limit stops for review.

```bash
python scripts/combine_spectra.py --recover-cycles --no-telluric \
  -o "${target}_reviewed_combine.fits" \
  --trace SPAT0248-SLIT0250-DET01 --trace SPAT0249-SLIT0250-DET01 \
  "$first" "$second"
```

Check `REJPER` (cycle length), `REJPASS` (recovery passes), `REJCYCLE`
(cycling pixels) and `REJFINAL` (final rejections) against the original traces.
For exactly two exposures, the experimental `--spike-guard` option tests
isolated positive spikes. A spike must exceed a uniquely matched peer by
five combined errors and its local neighbours by six single-pixel errors.
Inspect narrow emission in both inputs before adopting a recovery.

For a diagnostic comparison only, add `--experimental` to **`coadd_qc.py`**.
Its `--experimental-output trial.fits` option writes a new `QAONLY` file for a
stable trial or a single trace on its native grid. The nightly science list
and ASCII exporter exclude these files.

### Telluric correction

By default, `combine_spectra.py` attempts a [PCA telluric fit](telluric_ALFOSC.par)
after a flux-calibrated ALFOSC coadd. The original coadd remains available
even if the fit fails and is the default for ASCII export and photometry.

The correction applies over **6000–9000 Å**. Each run saves its corrected
FITS, model, parameters and log under `telluric/<coadd filename>/fit-*/`.
To refit an existing coadd, run the following command. Use `--maxiter` to
override the default limit of 12 rejection cycles.

```bash
python scripts/telluric_correction.py "$coadd" --day "$day"
```

Inspect transmission and the O₂ and H₂O residuals in **Telluric**.
A separate corrected ASCII export requires the latest fit to pass the
[quality checks](docs/nightly_log.md#telluric-correction) and every contributor
to have confirmed in-slit placement. Pass the original coadd to the exporter.

```bash
python scripts/convert_spec1d.py "$coadd" "$dataset" --telluric --no-plot
```

### ASCII files and provenance

The exporter writes vacuum wavelength in Å, flux density in units of
10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹ and 1σ uncertainty from inverse variance. It sorts
valid rows by wavelength and applies blue cutoffs of 3000, 3250, 3500, 3850
and 4000 Å. `--wlen-min` changes the last cutoff. Existing files of the same
name are overwritten. Omit `--no-plot` for the full spectrum and, when
available, a second view from the chosen cutoff to 9000 Å.

Keep the original raw frames and the matching dataset configuration. A
single-frame extraction also needs its trace catalogue. A OneSpec coadd
needs its history and contributing `spec1d` files in the configured science
directory. For a legacy external telluric correction that lost its history,
supply the original coadd with `--coadd-parent`.

Check `--obs-name` and `--red-name` before export. Both default to Avinash
Singh, and the exporter also includes Jesper Sollerman in `HOME_OBSERVER`.
Quote names containing spaces. `EXPTIME` describes the first exposure,
`INTTIME` sums the contributing exposure times and `NCOMBINE` counts them.
The effective exposure can vary by pixel.

## Nightly reduction log

Open `QA/nightly/YYYY-MM-DD/index.html` locally. On a desktop, successful
dataset preparation or the first successful checked science extraction opens
the log once per night. Later stages update it on disk. Reload the tab to see
changes. Use `--open-log` or `--no-open-log` on those commands, or set
`NOT_DRP_OPEN_LOG=0` for batch work.

```bash
# Open a saved log without rebuilding it
python scripts/nightly_log.py 2024-12-07 --open-only

# Rebuild offline from existing products, including after direct PypeIt runs
python scripts/nightly_log.py 2024-12-07
```

Start in **Reduction Overview**. Check **Issues** and the **Reduction archive**
for failed commands and stale files. Click a placement badge to see acquisition
images or an **Exposure checks** row to inspect that exposure.

| View | What to check |
| --- | --- |
| Acquisition and Extraction | Compare the catalogue position, observed peak and slit edges with the extracted trace and coadd membership. |
| QC and Calibrations | Review [arc and sky residuals](docs/nightly_log.md#wavelengths), optimal versus boxcar flux, [slit losses](docs/nightly_log.md#slit-losses-at-the-observed-peak), zeropoints and throughput. |
| Spectra and Telluric | Compare exposures, masks and the coadd with [ZTF g and r photometry](docs/nightly_log.md#ztf-comparison) and the atmospheric correction. |
| Emission lines | Inspect [line candidates](docs/nightly_log.md#emission-lines), [Hα along the slit](docs/nightly_log.md#trace-review), [wings and flash features](docs/nightly_log.md#halpha-wings-and-flash-features) and [contamination checks](docs/nightly_log.md#contamination-checks). |
| Downloads | Verify the source, calibration and wavelength cutoff before sharing FITS or ASCII products. |

The adjacent `report.json` records measurements, flags and provenance.
The log and its caches can contain private observing information. See the
[nightly log guide](docs/nightly_log.md) for archived reductions, QC thresholds
and linked files. Use `--refresh-photometry` for an online update of the public
ZTF comparison. To test a coadd against independent photometry, follow the
[photometry QC guide](docs/photometry_qc.md).

### Host subtraction and absolute slit losses

Each rebuild attempts host subtraction for eligible Grism 4 exposures. Open the
exposure review to download the separate point-source FITS or see why the fit
was withheld. Check the residual map and `VALID` mask in `SPECTRUM`. Compact
host light can remain. `ERROR` is conditional on the fitted model and
`MODEL_SPREAD` measures sensitivity to the model assumptions.

**Absolute slit-loss correction is off by default.** To write an additional
spectrum with the point-source flux and statistical errors divided by the
model transmission, run

```bash
python scripts/nightly_log.py 2024-12-07 --absolute-slit-loss
```

For automatic refreshes during a reduction, set
`export NOT_DRP_ABSOLUTE_SLIT_LOSS=1` and unset it afterwards. Standalone
builds use the command-line flag. The [automatic products](docs/nightly_log.md#automatic-point-source-spectra)
leave the PypeIt extraction, coadd and upload input intact. The separate
[host extraction trial](docs/host_photometry.md) is for diagnostics only.

## Upload to Fritz

ASCII exports record the requested target, raw inputs, trace IDs, placement
and available calibration hashes. Outside-slit or mixed placements produce
`OBJECT=UNIDENTIFIED` and `UPLOAD=BLOCKED`. Ambiguous, legacy and alias uploads
require explicit review of the selected file and destination.

1. Make `FRITZ_TOKEN` available in the environment before launching
   `jupyter lab` from the repository root. Keep credentials out of notebook cells.
2. Open [upload_fritz_avinash.ipynb](upload_fritz_avinash.ipynb). Set `path`,
   `date`, `object_name` and `idx_file`. Set `fritz_object_name` if the destination
   ID differs from the name in the file.
3. Review the selected spectrum, observation date, `observer_ids`, `reducer_ids`
   and recipient groups. The notebook uses the source's current groups plus
   any explicit `extra_group_ids`. For a host spectrum, set `data["type"] = "host"`
   before submission.
4. The main notebook sends the request when you answer **`y`** at its final
   prompt. Its `flag_submit` variable does not control that request. Clear
   notebook outputs before committing.

The [NEW](upload_fritz_avinashNEW.ipynb) and
[diffTNSZTF](upload_fritz_avinash_diffTNSZTF.ipynb) variants remain available
for existing workflows. For [PyNOT](https://github.com/jkrogager/PyNOT) reductions,
use [upload_fritz_pynot.ipynb](scripts/upload_fritz_pynot.ipynb). Select one
object extension per exposure in `inputs`. Review the masks, relative scales
fitted over 4000–9000 Å and combination on the first wavelength grid.
The errors omit scale uncertainty and covariance from interpolation.

## Running the tests

```bash
python -B -m unittest discover -s tests -v
```

The [offline suite](.github/workflows/tests.yml) uses synthetic spectra and
mocked network requests. It needs no observing archive or Fritz credentials.
[Multi-night validation](validation/README.md) covers real reductions,
injections and recovery trials using locally staged data. The LRIS helpers
are legacy code. See the [changelog](CHANGELOG.md) for project history.
