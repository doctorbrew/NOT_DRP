# NOT DRP audit: changes and remaining findings

Status for the offline import relative to `5a30f6f`, recorded 2026-12-17.
This update imports the already prepared changes. It does **not** close the full
original audit. Further ALFOSC/PyNOT fixes, LRIS completion, and experimental
photometry are deferred at the user's request.

## Scientific illustrations

These are deterministic **synthetic demonstrations**, not observations, fitted
calibrations, or evidence that previous reductions were affected. Red shows the
problematic behavior or assumption; blue shows the intended behavior. Blue does
not mean the corresponding fix is implemented: use the status table below.

| Panels | Figure | PDF | What the example demonstrates |
| --- | --- | --- | --- |
| 1–4 | [Calibration and selection](figures/calibration_and_selection.jpg) | [PDF](figures/calibration_and_selection.pdf) | Different wavelength solutions; a wrong response tilts a spectrum; a fallback selects a different object; an unmasked bad pixel resembles emission. |
| 5–8 | [Errors, coaddition, and S/N](figures/errors_coaddition_and_snr.jpg) | [PDF](figures/errors_coaddition_and_snr.pdf) | Zero errors imply false precision; shifted grids broaden/displace a line; `2/sigma` overweights noisy ratios; S/N requires `sqrt(ivar)`. |
| 9–12 | [Provenance and parameters](figures/provenance_and_parameters.jpg) | [PDF](figures/provenance_and_parameters.pdf) | Three 600-second dataset exposures do not describe a single exported exposure; cropping changes pixel coordinates; resolving power differs from FWHM; wavelength ordering matters. |

Panel 1 uses two invented linear dispersion relations. Panel 2 multiplies an
invented source by a response ratio varying from 0.6 to 1.4. Panel 4 explicitly
includes one rejected pixel to demonstrate its effect. Panel 5 offsets the red
markers horizontally by 0.15 pixels for visibility; the measurements are the
same. Panel 6 shifts the second grid by 8 Angstrom and uses simple interpolation
only to illustrate alignment; it is not a proposed uncertainty-aware resampling
implementation. Panel 7 compares normalized weights for ratio errors 0.1 and
0.4. Panel 8 uses arbitrary consistent flux/variance units. Panel 10 is a linear
pixel-coordinate example, not a complete WCS transformation. Panel 11 uses toy
Gaussian profiles and `R = wavelength / FWHM`; neither width is a measured
ALFOSC resolution. The imported configuration leaves `resln_guess=None`.

## Status of every original finding

| Original finding | Status in this update | Why it matters / what remains |
| --- | --- | --- |
| Incompatible science setups and calibration frames | **Partial** | Science detector window, grism, and slit consistency are checked. Arcs/flats still use proximity without setup/time matching. Panel 1. |
| Sensitivity selected by time alone | **Open** | A nearby but incompatible response can change spectral shape. No instrument/grism/coverage/age matching was added. Panel 2. |
| Converter silently selects HDU 1 after an error | **Open** | Wrong trace, missing catalogue, or bad selection can export another object. Combination-command selection was fixed; converter selection was not. Panel 3. |
| Export ignores masks and invalid uncertainty values | **Fixed** | Both supported table schemas now filter masks/nonfinite values/nonpositive inverse variance. Panel 4. |
| Metadata not tied to actual exported input | **Partial** | The malformed mixed-target/slit/grism condition is fixed. Exposure totals and trace metadata still come from the dataset/first reduced spectrum, not actual membership. Panel 9. |
| PyNOT coaddition grids and weights | **Open** | Grid alignment and the `2/ratio_err` weighting expression are unchanged. Panels 6–7. |
| Incorrect inverse-variance S/N calculation | **Open** | `plot_snr.py --ivar` still uses inverse variance as though it were inverse standard deviation. Panel 8. |
| Destructive trimming and stale coordinate metadata | **Open** | Trimming still overwrites its input with fixed bounds and does not update coordinate/section metadata. Panel 10. |
| Credentials printed; fixed sharing groups | **Partial** | Environment-based `FRITZ_TOKEN`, no authorization-header printing, cleared outputs, and selected-source group lookup are implemented. Additional sharing-group and observer/reducer IDs remain notebook defaults requiring inspection. |
| Ignored external command failures and shared coadd config | **Partial** | Combination checks subprocess exit status and uses a temporary input config. Sensitivity generation and flux calibration still ignore failures. Runs targeting the same output are not made concurrent-safe. |
| Broken archive cleanup/date substitution | **Open** | Literal `{date}` cleanup commands and unchecked shell failures remain in `prepare_dataset.py`. |
| Unfinished LRIS support | **Deferred** | No LRIS implementation was imported or repaired. |
| Missing environment specification, tests, and CI | **Partial** | Python 3.11/PypeIt 3.0.0 requirements and 23 local regression tests are added. No CI workflow was added. The new environment has not been installed end to end. |
| Plot helper predates the current house style | **Open for pipeline plots** | These audit figures use the installed canonical style, LaTeX, and PDF plus 300 dpi JPG export. Existing pipeline plotting code was not restyled. |

## Status of the offline-import issues

| Offline finding / proposed change | Status in this update | Benefit and limit |
| --- | --- | --- |
| Literal tokens and saved output credentials | **Fixed in repository copies** | Six notebooks use `FRITZ_TOKEN` and have no saved outputs. Offline originals are outside this repository. |
| Zero uncertainties and missing wavelength ordering | **Fixed** | Errors come from inverse variance and rows are sorted. Panels 5 and 12. A serialization regression also checks the actual exported error column. |
| Disabled detector-window assertion | **Fixed and extended** | Explicit validation includes science grism/slit and cannot be disabled with Python optimization. Calibration matching is still open. |
| Single exposure and wrong numeric coadd object IDs | **Fixed** | The existing command accepts one exposure with PypeIt 3.0 and uses trace names. The compatibility entry point calls that same implementation. Native output retains its data model and masks. |
| Notebook variants and stale preview metadata | **Fixed for selected-file uploads; consolidation partial** | The five ASCII-selection workflows reread the selected file and use its source/date/content together. The main notebook supports a source-ID override. Variants remain, and helper code is duplicated rather than packaged into one library. |
| Telluric option name and resolution meaning | **Configuration validated** | Uses `teltype=pca` in PypeIt 3.0, with resolving-power semantics documented. Parsing is validated; real-spectrum performance is not. Panel 11. |
| Offline sensitivity preset | **Imported with compatible parameter names** | UVIS tuning is retained, but parser acceptance does not demonstrate improved flux calibration. |
| Repository hygiene and documentation | **Added** | Generated products/credentials/caches are ignored, directories have placeholders, and the README documents the selected workflow and its limits. |

The earlier proposed commit title promising full ASCII "provenance" went beyond
what was implemented. The actual commits and changelog describe uncertainty,
masking, metadata-format, and consistency changes without claiming that broader
provenance work is complete.

## Operational consequences

These are control-flow and access effects, not quantities for which a synthetic
scientific improvement percentage would be meaningful.

```mermaid
flowchart LR
  token[Token in notebook output] --> exposure[Credential copied with notebook]
  env[FRITZ_TOKEN environment] --> clean[No token literal or saved output committed]
  fail[Engine returns failure] --> unchecked[Unchecked caller can continue]
  fail --> checked[Combination now stops with an error]
  shared[Shared combine.par] --> collision[Concurrent jobs can replace configuration]
  temporary[Per-run temporary config] --> separate[Independent input configurations]
  stale[Preview metadata from another file] --> wrong[Wrong source or date in upload]
  selected[Reread selected file] --> consistent[Content and metadata describe the same file]
```

Hard-coded sharing groups can widen the audience even when the token is safely
handled. Literal cleanup paths can leave raw archives/directories behind while
the user believes cleanup succeeded. An unfinished LRIS entry point cannot be
treated as a working reduction path. Version pins and local tests make behavior
more reviewable; they do not replace CI or a real-night reduction check.

## Reproduce the figures

Run `python docs/audit/illustrate_findings.py --style-dir /path/to/plot-style`
with the installed canonical `plot_style.py`, NumPy, Matplotlib, SciencePlots,
pypalettes, and LaTeX. The illustration-only packages are not additional runtime
requirements for reduction. Each figure is exported as PDF, 300 dpi JPG, and a
PNG for inline viewing. No input data, randomness, network, or Fritz access is
used. The script illustrates formulas independently of the reduction wrappers;
the regression tests, rather than these diagrams, verify implemented fixes.
