# Changelog

## Unreleased

- Search matched ALFOSC Grism 4 detector images for narrow emission. Add
  provisional line-system redshifts, spatial checks and acquisition-based
  point-source trials to the nightly log. Keep mask trials separate.

- Fit a separate PCA telluric correction after ALFOSC coaddition. Show the
  6000–9000 Å fit and band checks in the nightly log. Require a verified
  fit and confirmed slit placement for opt-in corrected ASCII exports.

- Stage nightly archive imports and write cropped FITS images separately.
  Match lamps to each exposure and report rejected targets independently.
- Validate sensitivity fits before publication using shared extraction
  and response checks. Allow exact standard selection.
- Add optional coaddition trials and paired spike checks. Exclude trial
  spectra from the nightly science list and ASCII exports.
- Align PyNOT spectra by wavelength and propagate masked errors. Export
  styled PyNOT, S/N and ASCII diagnostics as PDF and 300 dpi JPG.

- Draw spatial profiles, response curves, lamp and sky residuals from FITS.
  Flag individual exposures and compare coadds, extraction methods and ZTF
  photometry without changing the spectra. Include verified host trials
  and nightly QC collages.
- Publish an offline nightly HTML log as reduction stages finish, with
  original acquisition figures, exposure and trace membership, masked
  spectrum previews, two-dimensional sky checks, downloads and issues.
  Open the log once per night on local desktops during dataset preparation
  or checked science extraction. Support reopening a saved log offline.
- Generate acquisition and slit-placement plots automatically for ALFOSC
  science visits, with Gaia registration, optional Fritz and Legacy Surveys
  references, DS9 regions and explicit warnings for incomplete checks.

## 2026-12-20 — Fork integration

- Add opt-in ALFOSC extraction checks, explicit sky recovery and partial calibration of copies within a reviewed response.
- Validate trace selection and coadd membership, preserve masked uncertainties in exports and correct inverse-variance S/N.
- Report coaddition rejection cycles and compare fluxed spectra with independent ZTF photometry without rescaling them.
- Share Fritz upload helpers across the notebooks. Require explicit selection of additional recipient groups.
- Keep the original offline audit below as a historical record. The experimental spatial extraction remains separate.

## 2026-12-17 — Offline spectroscopy updates

Imported and reconciled the offline ALFOSC spectroscopy workflow with NOT_DRP.
This entry records the changes relative to `5a30f6f` (the previous repository
HEAD). The offline `notreduce/base` directory is not part of these commits.

### Environment and repository contents

- Added `environment.yml` for a dedicated `not-drp` Conda environment using
  Python 3.11 and the dependencies in `requirements.txt`.
- Pinned PypeIt to 3.0.0 and ztfquery to 1.28.0; declared compatible ranges for
  NumPy, SciPy, Astropy, ccdproc, Click, packaging, Jinja2, Matplotlib, requests,
  JupyterLab, ipykernel, and nbformat. Existing local environments were not
  modified. The requirements are a supported dependency specification, not a
  complete lockfile.
- Added `.gitignore` rules for credentials in `.env` files, virtual environments,
  Python caches, notebook checkpoints, macOS metadata, observing data, and
  generated reduction products and parameter files.
- Removed tracked `.DS_Store` files from `calibs`, `datasets`, `raw`, `scripts`,
  and `sw`. Added `.gitkeep` placeholders in `raw`, `calibs`, `datasets`, `sci`,
  `sens`, and `QA` so the expected working directories survive a fresh clone.

### Sensitivity and telluric configuration

- Updated `etc/sensfunc.par` with the offline UVIS settings using PypeIt 3.0
  parameter names: `use_flat=False`, blue/red extrapolation of 0.1,
  `hydrogen_mask_wid=2.0`, `samp_fact=1.5`, `extinct_file=closest`, and
  UVIS `resolution=300`. Removed the empty IR section; did not import the
  unsupported legacy `flatfile` option.
- Added `telluric_ALFOSC.par` targeting PCA tellurics in PypeIt 3.0, as available
  in the local `efospec` environment. Uses `teltype=pca` and
  `TellPCA_3000_26000_R10000.fits`, with a third-order polynomial continuum over
  6000–9000 Angstrom.
- Left `resln_guess=None` for PypeIt's sampling-based estimate and documented
  that an explicit value is dimensionless resolving power, wavelength/FWHM.

### Dataset validation and ASCII export

- Replaced the detector-window assertion in `scripts/create_datasets.py` with
  explicit validation of `DETWIN1`, `ALGRNM`, and `ALAPRTNM`. Empty selections,
  masked settings, and mixed setups raise an explanatory error even when Python
  assertions are disabled.
- Added `prepare_spectrum` to `scripts/convert_spec1d.py` for both extracted
  (`OPT_*`) and coadded (`wave`, `flux`, `ivar`) table schemas. It respects pixel
  masks, excludes nonfinite values and nonpositive inverse variances, preserves
  uncertainties as `1/sqrt(ivar)`, and sorts rows by wavelength before applying
  the export cutoffs. Entirely invalid spectra raise an error.
- Fixed the mixed target/slit/grism check so each metadata field is checked
  independently and a mismatch raises an error.
- Imported the offline ASCII conventions: `KEY=value` observation comments,
  removal of the ambiguous `HEADER` sentinel, and default observer/reducer
  attribution of Avinash Singh. Attribution remains overridable via CLI options.
- Set `EXPTIME` to the first science exposure and `INTTIME` to the sum of science
  exposure times; `NCOMBINE` remains the number of science frames in the supplied
  dataset. This metadata still comes from that dataset, not a reconstruction of
  the coadd's actual input history.

### Single- and multiple-exposure combination

- Updated `scripts/combine_spectra.py` to accept one input with PypeIt 3.0 or
  newer, while rejecting empty input and reporting missing/older engines for the
  single-exposure path. The supported environment pins 3.0.0.
- Kept PypeIt's native coadd output format. Added
  `scripts/combinenew_spectra.py` as a compatibility entry point to the same
  implementation instead of importing the offline manual FITS-writing path.
- Preserved catalogue trace names when passing objects to PypeIt. Explicit
  selections work by name or zero-based index, including single-object
  catalogues; invalid names, negative/out-of-range indices, and empty catalogues
  fail instead of silently choosing another trace. The default multiple-object
  selection remains the trace nearest pixel 250.
- Replaced the shared `combine.par` input with a temporary per-run file, used
  absolute spectrum/output paths, and saved engine parameters beside the output
  as `<output>.coadd1d.par`. Subprocess failures now propagate. Existing output
  protection through `--overwrite` remains in place.

### Fritz notebooks

- Added `upload_fritz_avinash.ipynb`, `upload_fritz_avinashNEW.ipynb`,
  `upload_fritz_avinash_diffTNSZTF.ipynb`, and `scripts/upload_fritz.ipynb`;
  updated `scripts/upload_fritz_pypeit.ipynb` and
  `scripts/upload_fritz_pynot.ipynb`.
- Replaced embedded authentication with `os.environ["FRITZ_TOKEN"]` throughout
  these six notebooks. Cleared all saved outputs, execution counts, and execution
  or widget state before their first commit.
- Replaced machine-specific data roots with paths derived from the notebook
  working directory. Users can point `path` at an observing-night directory;
  PyNOT retains its `raw/` subdirectory convention.
- Combined the useful group lookup changes across variants: URL-encoded source
  IDs, a 30-second request timeout, HTTP/API error propagation, response-shape
  checks, and support for the observed group response formats. Group inspection
  does not itself change the upload audience. Removed the unused duplicate
  helper from the NEW variant.
- In the five ASCII-upload workflows, validate the selected index and reread the
  selected file for its contents and metadata. Accept both `KEY=value` and
  `KEY: value` comments, preserve the first spectrum row, and require `OBJECT`
  and `DATE-OBS`. Fetch recipient groups for the actual upload source rather
  than retaining metadata/groups from the last previewed spectrum.
- Added an optional `fritz_object_name` alias to the main and NEW variants;
  retained the explicit ZTF alias in the diffTNSZTF workflow. Upload confirmation
  and source links use the selected source and observation metadata.
- Defaulted explicit submission flags to false and retained interactive
  confirmation where present. Repaired invalid scratch-cell syntax and a shell
  listing in the PyNOT notebook; its numerical combination algorithm was not
  redesigned.

### Documentation and verification

- Updated `README.md` with environment setup, external command requirements,
  single-exposure processing, PCA tellurics and resolution units, ASCII error
  handling, notebook selection/aliases, environment-based authentication, and
  the test command. Corrected the dataset directory, SNR selection option, and
  number of ASCII exports; removed obsolete `pipenv run` prefixes.
- Added 23 regression tests in `tests/test_spectrum_exports.py`,
  `tests/test_fritz_notebooks.py`, and `tests/test_combine_spectra.py`. They cover spectrum errors/masks/order, setup
  validation, notebook syntax and credential/output hygiene, selected-file
  upload metadata, group failures, and combination CLI selection/error handling.
- Corrected a stale uncertainty-column reference in the ASCII writer; a
  regression test writes and rereads all five exports to verify their errors.
- Validation passed: all 23 tests, `git diff --check`, dependency resolution via
  pip dry run, and parsing both configuration files with PypeIt 3.0.0. A separate
  synthetic single-exposure check exercised native PypeIt coadd arithmetic and
  a OneSpec FITS write/read round trip with the input loader mocked. Recovered
  offline credential values were absent from the repository files to be added.
- No real observing night was reduced, no spectra were uploaded, and no plots
  were generated during validation. Telluric and sensitivity tuning still need
  inspection on real spectra. Older reduced FITS data models are not migrated
  by changing the environment. Calibration-frame matching and the converter's
  broader object-selection/provenance behavior remain outside these fixes.
- Experimental offline photometry scripts were not imported; existing LRIS
  helpers remain legacy code.
- Added `docs/audit/README.md` mapping every original audit finding and offline
  import issue to its actual status. The remaining audit fixes are explicitly
  deferred; this import is not a full audit remediation.
- Added a reproducible illustration script and three synthetic figures (12
  panels), each as PDF, 300 dpi JPG, and PNG. They explain calibration, trace
  selection, masking, uncertainties, coaddition, S/N, provenance, trimming,
  resolving power, and ordering. These explanatory plots are separate from
  validation and make no claim about the quality of previously reduced spectra.
