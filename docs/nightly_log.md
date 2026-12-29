# NOT/ALFOSC nightly reduction log

Open `QA/nightly/YYYY-MM-DD/index.html` locally. The observing date comes
from the raw folder, so an exposure after midnight stays with its night.
The overview lists science exposures and standards by UTC. Select a view
and jump to a target, or click a placement flag. Click a figure to enlarge
it and click again for native resolution. The nightly collages expand above
the individual targets.

The log opens in **Pearl** (charcoal on white) by default. Choose **Eclipse**
(pearl on charcoal) or **Jade** (teal on pale mint) in the header.
The browser remembers your choice when local storage is available.
Switching themes preserves the selected view and expanded sections.
Printed pages use Pearl. Figures and downloads keep their original colours.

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
  --acquisition-run QA/acquisition-validation/QA/acquisition/2026-12-19/run-20261221-175552-003611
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
  large extraction PDFs and response FITS files, use local relative links.
  Keep the original directory layout. The report can contain private data.
- The extraction table reports PypeIt trace metadata. Flux columns indicate
  their presence only. The 2D panels show DET01-SCIIMG and its difference
  from DET01-SKYMODEL, with independent stretches. Dashed blue curves on
  the first panel are extracted trace centres.
- **Spatial profiles** in Extraction and QC show the mean processed signal
  and sky in the 4000–5500, 5500–7000 and 7000–9000 Å bands. Each band
  includes its lower bound and excludes its upper bound. NOT_DRP uses the
  detector wavelength map and identical finite pixels with zero BPMMASK
  and positive finite IVARRAW for both curves. The lower rows zoom in on
  the difference around each trace, within 45 spatial pixels. The red line
  gives the median trace centre for that band. Shading follows fractional
  boxcar coverage from TRACE_SPAT and BOX_R_PIX (legacy BOX_RADIUS), not
  the optimal weights. The files do not establish which pixels went into
  the original sky fit. A strong trace alone cannot identify a transient.
- **Calibrations** shows the measured zeropoints, saved response curve,
  throughput and calibrated standard. A reference model is overlaid when
  supplied by the response file. Candidate files must match the standard
  start time, instrument, grism and slit. Consult the FITS histories for
  actual usage. The calibrated standard is an internal consistency check.
- NOT_DRP draws the QC panels from FITS with the shared LaTeX plot style,
  saving individual PDFs and 300 dpi JPGs plus a dated single-page QC
  collage. Missing inputs are flagged in Issues. Stock PypeIt plots stay
  in their original directories and are never substituted into the report.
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

Experimental coadds marked `QAONLY` are excluded from the science list,
trace membership and exports. Review their separate rejection report.
For lamp matching, use `create_datasets.py --report lamps.json` with the
night argument and a fresh path. A rejected target can leave other targets
ready for reduction. Check the report before using earlier configurations.

## Exposure and coadd checks

The exposure table links to the corresponding QC rows. The report records
the numbers and flags under `validation.exposures` and `validation.coadds`
in `report.json`. These provisional screens request human inspection.
They never move the wavelength scale, rescale fluxes, replace an extraction
or send a product to another service. Missing evidence is reported explicitly.

<a id="host-lines"></a>

### Emission lines

The nightly builder runs an offline search for each matched unbinned ALFOSC
Grism 4 science pair. To process existing reductions, rerun
`python scripts/nightly_log.py 2026-12-19 --root /path/to/reduction`.
The **Emission lines** tab shows the spectrum in counts, a rectified 2D window,
a representative local fit and spatial profiles. Expand the details for
evidence and model settings. An off-slit spectrum describes only the light
observed. No candidate becomes an accepted redshift or a host identification.

The search adapts EFOSpec's detector-count and spatial checks (revision
`bce179d`). It uses the unique coadd trace or a unique extraction. Multiple
unselected traces, different exposure headers, inconsistent wavelength grids
or unsupported configurations leave the check unavailable. Each exposure uses
its own arc FWHM in pixels times the dispersion. WAVEIMG divided by VEL_CORR
gives topocentric vacuum wavelengths within the arc line range. No catalogue,
coadd flux, telluric correction or photometry seeds the search.

- Rectify SCIIMG and propagate diagonal IVARRAW variance. Estimate a separate
  median sky beyond 40 pixels with at least 20 samples. Require complete
  unmasked sums within ±20 pixels. Retry at ±10 only for an unresolved search.
  Grey regions exclude strong sky lines and oxygen absorption. A residual may
  still be visible there. The red region identifies the displayed zoom.
- Search −0.003 ≤ z ≤ 1 for [O II], Hγ, Hβ, [O III], Hα+[N II] and [S II].
  A multi-group candidate needs at least three consistent groups with peak
  S/N ≥ 5, Δχ² ≥ 30, supported cores and unconstrained widths. At least
  two groups must have coherent localized emission. Ambiguous systems and
  failed spatial checks retain no preferred z.
- If the blind search is unresolved, test the Hα+[N II] blend with common
  redshift and width and a fixed 3:1 [N II] ratio. Require localized emission,
  ≥80% usable coverage in each core, Hα and [N II] 6584 S/N ≥ 5, Δχ² ≥ 30
  over a fitted Hα-only model and reduced χ² ≤ 3. This is one provisional
  group. Fit errors omit wavelength, sky, resampling and identification
  systematics. Inspect the arc and sky checks separately.
- Check peak offsets on native detector pixels using two line and two
  continuum windows before and after the saved sky subtraction. The fitted
  linear continuum covariance contributes to the profile variance. Require
  two independent, stable groups with complete support and peak S/N ≥ 5.
  Peaks within two pixels of the trace are coincident. Consistent peaks
  farther away suggest offset emission. Coincidence cannot separate an
  unresolved galaxy nucleus from a transient. When native measurements
  lack support, rectified central-band and sideband profiles are descriptive
  only. Each is normalized separately.
- An optional sensitivity check runs automatically when BIT08 identifies
  EXTRACT. It reinstates only pixels carrying that flag alone. Where the
  full-mask search is unresolved, the labelled trial zoom compares the
  relaxed counts with the dashed full-mask spectrum. Its result never
  replaces the primary measurement.
- When the trace matches the acquisition-based seeing estimate and flux
  calibration is available, a separate [point-source trial](host_photometry.md)
  uses the measured Moffat beta and seeing adjusted to 6000 Å and the
  exposure airmass. The experimental QAONLY FITS contains the point-source
  fit and eight sensitivity tests. It cannot replace the science extraction.

The dated log's `host-lines/` directory stores JSON fit evidence, NPZ
spectra and profile windows, QA FITS and PDF/300 dpi JPG figures. Each
collage covers up to four exposures. The builder checks input, code and
output hashes before reuse. A changed cached product is withheld. Find the
summaries under `validation.host_lines` in the nightly manifest.

### Halpha wings and flash features

Open **Emission lines → Hα wings and flash features**. A provisional
redshift locates test windows only. The log shows two neighbouring
apertures and the trace, each seven detector columns wide. Subtracting
the mean of the two flanks cancels a spatially constant or linear
background, including the shared sky estimate. The difference retains
light concentrated at the trace. Seeing wings, a compact H II region,
a neighbouring source or curved galaxy light can bias it. This diagnostic
does not change the extraction or establish an origin.

- Compare the [N II] doublet on the two sides with the central excess.
  Both lines share the Hα core velocity and velocity width. The stronger
  [N II] line has three times the integrated counts of the weaker line.
  The reported [N II] Δχ² comes from refitting without the doublet.
  Zero is a fitted boundary. The two nitrogen lines are not independent
  detections. Widths below the arc resolution can reflect slit underfill.
- The single-width model spans 0.6–4 times the local arc FWHM. The
  alternative adds Hα wings to a core of 0.6–1.6 times the arc FWHM.
  Gaussian σ values of 25, 40 and 60 Å and symmetric exponential
  e-folding lengths of 30, 45 and 65 Å are rest-frame templates.
  Both use a Gaussian arc response integrated across detector bins.
  The comparison excludes sky bands, [O I] 6365, He I 6678 and [S II].
  A similar fit with both shapes leaves the mechanism unresolved.
  See [Huang & Chevalier](https://arxiv.org/abs/1712.01237) for physical
  scattering profiles. Template widths are not wind velocities.
- For the contrast, 300 paired noise draws use the fitted single-width
  model and the maximum improvement across both shape grids. The 99th
  percentile is a local review threshold. The trace, a five-column
  contrast and a quadratic continuum must also exceed this reference.
  These checks overlap. Missing cores, incomplete wings, grid boundaries,
  uncertain placement or inadequate arc support can withhold a flag.
  No correction for the redshift search, resampling covariance, PSF
  mismatch or multiple exposures is implied.
- Compare He II, C IV and Hβ windows across exposures and nights.
  The excess uses a weighted linear continuum on both sides, propagating
  its covariance and inflating it for poor sideband fits. Each window
  requires complete valid core samples. The window names are hypotheses.
  Check for blends and changes in resolution and slit position before
  interpreting apparent evolution. Early high-ionisation lines that fade
  support a [flash interpretation](https://arxiv.org/abs/2008.09986).
  Neither a narrow Hα peak nor an exponential fit suffices by itself.

The trace evidence JSON records the apertures, trial grids, counts,
conditional covariance, sideband support and simulation settings.
The corresponding NPZ contains full-mask spectra, uncertainties, model
curves, retained bins and the joint null statistic. All fits use detector
counts and topocentric vacuum wavelengths.

### Contamination checks

Expand each exposure under **Emission lines**. The checks use the selected
trace and preserve the extraction, pixel masks and redshift decisions.

- **Point and extended light** fits the spatial profile in each rectified
  wavelength row within ±28 pixels. A Moffat point source, an extended
  profile and a linear residual sky share the fit. Compare centred and
  asymmetric profiles of FWHM 26 or 32 pixels at offsets up to 9 pixels.
  One shape is selected across the exposure. Fit well-separated stellar
  neighbours simultaneously and mask other neighbours.
  Inspect the input, both components and the residual on separate display
  scales. Compare signed counts within ±5 pixels on a common scale.
  The PSF uses the acquisition estimate where available and otherwise
  the trace width as a proxy. A compact host can enter the point component.
  Check the covariance, residual structure and masked neighbours before
  interpreting a separation. A failed support check leaves a reason.
- **Cosmic-ray audit** groups consecutive detector rows carrying the CR
  bit within ±10 pixels. Expected line windows and repeat peaks are separate
  checks. A masked interval can overlap an expected line by chance.
  The repeat check requires a complete resolution element in a different
  exposure of the same visit, two continuum sidebands and a local excess
  of at least 5σ. Multiple tested positions, broad structure and unrelated
  emission can generate flags. Review the 2D pixels before any re-extraction.
- **Nebular redshift** fits one velocity across usable exposures in a
  visit, with separate continua, line strengths and widths. The log requires
  verified placement and two independent groups including [O II], [O III]
  or [S II]. A marginal group needs support in repeats at a common velocity.
  The conditional half-range includes a grid step and unresolved blend
  floors. It excludes calibration and identification errors. A redshift
  here does not identify a host or update the science spectrum.
- **Hα wing limits** use 2,000 simulated spectra per Gaussian width after
  a covered nondetection. The test refits the continuum and narrow amplitudes
  at fixed core kinematics on the retained wavelength samples. The 95% bound
  is the injected signal for which at least 95% of fits exceed the observed
  signed amplitude, with negative observations floored at zero for the bound.
  These limits apply to central minus mean flank counts. They omit resampling
  covariance, PSF and background model uncertainty and searches over widths.
  No absolute line flux, scattering mechanism or luminosity follows.

- **Unresolved window limits** use a pixel-integrated Gaussian at the local
  arc FWHM for He II, C IV and Hβ. Each test injects 2,000 lines into noise
  and refits the two continuum sidebands. It requires a complete core,
  sideband support, a verified placement and an absolute window S/N below 3.
  The C IV test uses a single unresolved blend at 5808 Å. These bounds refer
  to the specified templates and apertures only.

The trace NPZ stores component maps, the valid mask, fit covariance and
signed counts. The nightly JSON stores repeat fits and mask matches under
`validation.trace_review`. A sparse acquisition registration uses at least
four reciprocal Gaia matches, the detector scale and leave-one-out checks.
It always requires manual review, even when the predicted position falls
within the slit.

### Trace review

Open **Emission lines** and expand the cards under each exposure. The trace
review runs automatically after the independent host search on unbinned
Grism 4 products. It adapts the EFOSpec weak-line, geometry and paired-width
diagnostics from revision `eb51ee7`. All distances use ALFOSC DET01 pixels.

- **Hα along the slit** shows continuum-subtracted 2D data and seven
  five-pixel slices centred near 0, ±5, ±10 and ±15 px. The signs denote
  decreasing and increasing detector columns along the slit. They have
  no assigned compass direction. A long slit does not resolve positions
  across its width. Compare the two sides at each distance on the same
  scale. The vertical scale can change between distances.
  The core spans one arc FWHM and can include [N II]. Each column uses
  fractional pixel overlaps and a linear continuum fitted on both sides.
  Slice integrals require all five columns. The flank test compares paired
  columns at 4–10 px with the central five, requiring at least five matched
  pairs and three central columns including the centre. It tests a Moffat
  seeing proxy over ±15% in FWHM and ±0.5 px in centring. Review a flank
  with line S/N ≥3 and ≥3σ excess over that envelope. Check its excess over
  the adjacent continuum separately. The errors include continuum covariance
  but omit shared sky errors and PSF systematics. A flag alone cannot
  identify the emitting object or demonstrate extended line emission.
- The signed difference uses the positive minus negative flank on matched
  detector columns. The continuum comparison tests the difference in
  line-to-continuum ratios when both continua exceed 5σ, including the
  covariance from subtracting the fitted continuum. Repeat checks require
  a common visit, consistent redshift seeds within 0.0015 and the same
  sign at ≥3σ. Reversing the field orientation can reverse the sign.
  These tests do not establish a physical origin.
- If the final open frame cannot supply a PSF, a registered wide image
  from the same visit can supply a separate spatial proxy for an inside
  placement. It must precede the open exposure by less than ten minutes,
  have consistent binning and scale, and give at least three consistent
  stellar fits with median FWHM ≥2 binned pixels. This proxy is used only
  in the along-slit comparison. It cannot trigger a flux correction.
- The broad-base check reports the minimum recovery across injected
  widths at fixed S/N 10 and counts complete off-trace controls.
  Recovery below 90% is flagged for review. The JSON also records changes
  in fitted narrow Hα counts across aperture, continuum and sky trials.
  These are conditional sensitivity checks. A weak recovery cannot rule
  out a broad component.
- **Hα at the trace** compares narrow Hα and [N II] with the same model
  plus a nonnegative broad Hα profile on identical samples. The [N II]
  ratio is 3 to 1. Pixel-integrated Gaussians share a velocity shift.
  The observed narrow FWHM grid spans 0.6–1.6 times the local arc FWHM.
  The broad templates use rest σ of 25, 40 and 60 Å convolved with a
  Gaussian arc proxy. Slit illumination can change the effective resolution.
  No intrinsic width is reported.
- **Broad-base sensitivity** plots a separate fixed rest σ = 40 Å fit
  and its residuals. The change in narrow Hα and [N II] 6585 counts is
  the fitted value with a broad term allowed minus the narrow-only value.
  An EXTRACT-only fit is explicitly labelled and never supplies a detection.
- The default ±10 pixel sum uses the independent median sky. Check ±6,
  ±20, seeing-scaled and shifted apertures, the saved PypeIt sky, a shorter
  continuum window, quadratic curvature, a fixed absorption template and
  the fixed 40 Å trial. The local arc scale uses at least three accepted
  width samples within 350 Å of Hα, otherwise the exposure-wide arc estimate.
  The 200 narrow-only simulations repeat the grid search with diagonal noise
  and available off-trace residuals. Injected profiles have nominal template
  S/N 10. The local 95th percentile is a review threshold. It does not
  calibrate multiple redshift searches, sky systematics or host identity.
- A single provisional redshift from another exposure of the same in-slit
  visit may locate a diagnostic window. The log identifies that input and
  any conditional or extraction-mask seed. Neither changes the blind search.
  Missing cores or wings, an uncertain seed and disagreement between repeats
  prevent a broad-line conclusion. Transient and unresolved host emission
  at the same position remain degenerate.
- **Trace vs nearby peak** needs a localized feature at spatial S/N ≥5 within
  20 pixels, separated by at least one matched aperture width. Geometry
  uses the plate scale, seeing and neighbouring traces. If the strongest peak
  lies on the trace, a weaker local maximum must have seven valid columns,
  no masked gap to the main peak and prominence ≥30% of its height and
  ≥3 times the local noise. Multiple eligible secondary peaks prevent
  automatic selection. The paired fit
  uses two flanking sky bands with a linear model per rectified row, 150
  shared-sky noise trials and ±2 pixel shifts. The log shows both fits,
  residuals and observed width difference when supported. Otherwise it gives
  the reason the comparison was withheld. This comparison alone cannot trigger subtraction.
- **2D line windows** shows pre-sky and saved-sky cutouts on a common
  wavelength grid and native spatial profiles with continuum covariance.
  The weak search keeps up to 12 peaks, 72 seeds and three tentative pairs.
  Each radius samples the same exposure. Bracketing continua and complete
  line windows are required for spatial integrals. When the complete Hα+[N II]
  blend is masked, a labelled core-only profile can still be shown.
- **Detector, sky and masks** shows the arc-supported region, trace, boxcar
  edges, cosmic rays and extraction rejections. Six contrast bins test for
  light on the trace. Wing growth stops at the noise floor or reports a
  neighbour or detector limit. Sky lags compare the two slit sides in six
  wavelength intervals. The edge check predicts the first and last lamp
  IDs after omitting each in turn. Neither check shifts the wavelength scale.

The host and Hα aperture previews sum measured detector rows when the maximum
wavelength tilt across the aperture is ≤0.10 spectral pixel. These views avoid
losing two rows when one interpolation neighbour is flagged. Grey segments
in the host overview and open circles in the zooms mark separate trials that
allow only the EXTRACT bit. Cosmic rays and other detector defects remain
masked. No gap is interpolated for the preview. The primary fits still
require complete rectified apertures. The log counts valid core and wing
samples separately, including the impact of the 6850–6960 Å O₂ B exclusion.

Checked reductions save `sci/<dataset>/reduction-evidence/capture.json` and
the input masks of each global sky pass, including pre-trace CR flags.
These are the selections supplied to the fitter, before its internal
rejection. Older products cannot recover these masks from SKYMODEL.

See `validation.trace_review` in the nightly manifest for hash-addressed
JSON, NPZ, PDF and 300 dpi JPG evidence. The review-only `Flux2D.fits`
uses SCIIMG minus SKYMODEL, the exposure's BOX_FLAM / BOX_COUNTS scale
interpolated at detector wavelengths and flux-conserving bin overlap.
It retains the saved vacuum velocity frame and diagonal raw variance.
The builder requires full bin support, agreement with native boxcar flux
and at least 100 common rectified bins with summed absolute differences
≤5% of summed absolute reference flux. This checks internal consistency.
No telluric correction, upload, external validation or coadd scaling is implied.

### Optional trace trials

Use **Trace evidence** to locate the parent JSON and choose a new output
directory. The example compares two nearby windows and six independent sky
alternatives on common held-out pixels. It repeats the Hα test for the
specified rest widths. Supply `--z` to test an explicit topocentric redshift.

```sh
python scripts/trace_trials.py "$TRACE_JSON" QA/trials/visit-1 \
  --offset -14 --offset 14 --width 8 --sky --broad 25 --broad 40 --broad 60
```

Nearby extractions use the saved sky, common valid samples and a local
linear continuum. Reported EWs are observed-frame Hα+[N II] blend estimates
in Å, positive for emission, with diagonal errors and continuum covariance.
Incomplete windows or weak continua withhold the EW. The sky trials use
40-pixel bands starting 40 or 52 pixels from the median trace and polynomial
degrees 0–2. None replaces the reduction.

For an exposure that reached global sky fitting, inspect counts even when
extraction failed. Select one or more DET01 positions or omit `--position`
to inspect up to five profile peaks. This uses the first capture and a row
median, with no wavelength or flux calibration.

```sh
python scripts/trace_trials.py "$CAPTURE_JSON" QA/trials/recovery-1 \
  --raw ALJl190093.fits --position 249 --width 8
```

### Telluric correction

The **Telluric** view shows the original flux, corrected flux and fitted
transmission for each science coadd. The grey windows correspond to the four
close-ups. Expand **Band residuals and fit details** for the measurements,
fit log and parameters. The nightly collage includes the observed spectrum
even when the intended target was outside the slit.

PypeIt fits a cubic continuum and a PCA atmosphere over 6000–9000 Å.
Within that interval the corrected flux is F/T and the inverse variance is
ivar × T². This propagates measurement errors only. The bounded FITS keeps
the original flux, inverse variance and mask elsewhere, with transmission
set to one. The native PypeIt output in `pypeit_raw.fits` may extrapolate
far outside the fit and is retained for diagnosis only. Telluric correction
does not recover slit losses, remove sky emission or establish source identity.

For O₂ B (6860–6950 Å), H₂O (7150–7350 Å), O₂ A (7580–7710 Å) and H₂O
(8120–8380 Å), compare the median of |F/C − 1| on the same good pixels.
C is a straight line through the original median fluxes 20–90 Å beyond
each band edge. Source features and noise can bias this statistic.
These provisional checks withhold corrected ASCII when any of the following apply.

- The optimizer failed or the fit reached its rejection iteration limit.
  A separate initial continuum iteration warning is shown in the details.
- A valid pixel was lost, transmission falls below 0.25 or exceeds 1.05,
  or the O₂ A model never drops to 0.95.
- A band has fewer than eight samples, a gap wider than a quarter of its
  width, fewer than five samples on either side or a nonpositive continuum.
- A corrected residual exceeds 15% or increases by more than three percentage points.
- Any contributing frame lacks confirmed in-slit placement.

The log rebuild checks the latest fit against the original coadd, model,
saved hashes, wavelength grid and propagated flux and variance. It stores
the measurements under `validation.telluric` in `report.json`. A stale
or failed fit never falls back to an older correction. Inspect evidence
of intrinsic features and residual absorption before scientific use.

### Wavelengths

- Each arc panel uses the single-slit WaveCalib named in the DET01 spec2d
  header, under the current reduction's calibs directory. The slit ID,
  accepted line count, wavelength endpoints and pipeline RMS must agree
  with the saved solution. The table retains assigned vacuum wavelengths,
  pixels, ion labels and fit membership, including rejected lines. The
  residual is the interpolated saved solution at the line centroid minus
  its assigned wavelength. The displayed Å RMS excludes rejected lines.
  The exposure table flags a saved RMS above 0.30 pixel. This checks the
  existing fit and cannot independently establish line identity.
- **Sky line residuals** use median off-trace detector counts and the corresponding
  median sky-subtracted residuals. The central 200 pixels exclude at
  least 20 pixels or twice the trace FWHM around each trace. Masked
  pixels and nonpositive inverse variance are excluded. Rows require
  25 samples. Dividing WAVEIMG by VEL_CORR returns the topocentric grid.
  The atmospheric [O I] lines at 5577.338, 6300.304 and 6363.776 Å in air
  appear at **5578.89, 6302.05 and 6365.54 Å in vacuum**. The first two
  are anchors. The third provides a separate check. These windows test
  the saved background subtraction. The sky fit covers the spectrum.
- Each centroid comes from a Gaussian plus linear continuum within 30 Å.
  Require amplitude above eight times the fit residual scatter, a resolved
  width inside the fit bounds and a formal centroid error at most 2 Å.
  Review missing anchors, offsets or disagreement above 3 Å and peak
  absolute sky residuals above 10% of the fitted amplitude. Sky offsets
  describe the saved product after any reduction corrections. A low
  residual does not rule out an offset of the object within the slit.

### Automatic point-source spectra

The nightly builder checks the sky position, through-slit peak and detector
trace together. It requires a unique trace within 0.8″ of both predictions,
agreement of the two predicted positions within 0.8″, registration RMS
below 0.25″, and an inside-slit placement. Check dithered observations
individually. A detector displacement can break the match. A reviewed
finding chart can supply a position when TNS is missing. In the acquisition
cache, use `finding_charts.json` keyed by exact target with `ra_deg`,
`dec_deg` and a nonempty `source`. A disagreement above 0.3″ with TNS
requires review. Regenerate the acquisition after changing the cache.

For an eligible trace, the host-subtracted spectrum is the flux-calibrated
point coefficient of the simultaneous 2D fit. The conversion uses the
matching boxcar flux per count. It requires an acquisition PSF from at
least three stars and spatial evidence for a distinct source. A trace-width
proxy suffices only for diagnostic maps. Compact host light can remain.

- Require valid pixels within ±5 pixels, reduced χ² below 5 and absolute
  point–host correlation below 0.95. Vary seeing by ±10%, centroid by
  ±0.35 pixel and host width by +20%. Reject rows that move by more than
  30% of the absolute point amplitude plus two conditional errors.
- Require the native optimal mask and positive inverse variance, a consistent
  wavelength grid and a usable response. At least 100 rows and half the
  sampled range must survive. Review any missing response history separately.
- Read `SPECTRUM` in each FITS. Use `VALID` with `WAVE`, `FLUX`, `ERROR`
  and `MODEL_SPREAD`. Invalid fluxes and errors are NaN. `ORIGINAL_OPT`
  preserves the parent extraction for comparison. `ERROR` is conditional
  on the fitted model and omits spectral covariance. `MODEL_SPREAD` measures
  sensitivity to assumptions. It is not a calibrated standard deviation.
  The primary header records `HOSTSUB`, `SLITCOR`, `TRACEID` and input hashes.
  `METADATA` stores UTF-8 JSON with the model and provenance.

With `--absolute-slit-loss`, write another FITS with flux and error divided
by the full point-source transmission T at each observed wavelength.
Use only 4000–9000 Å, T ≥ 0.20 and transmission spread below half of T.
The spread samples seeing and centring offsets and contributes in quadrature
to the model sensitivity. The result estimates light lost at the target slit.
The standard star, guiding drift and absolute flux scale still require
independent checks. Rebuilding without the flag omits this product from
the log and keeps earlier files on disk. Neither mode edits parent spectra.

The nightly JSON lists products or withholding reasons under
`validation.science_products`. Sibling dated reports allow joint redshift
checks and comparison of the Hα blend along the slit. The latter aligns the
directed slit axes within 10°, reverses opposite directions and matches
spatial resolution. Profiles are normalized for shape comparison. Differences
in seeing, extraction and centring can mimic evolution.

### Slit losses at the observed peak

The QC view shows a stellar profile, across-slit differential atmospheric
refraction (DAR) and transmission for each eligible science exposure.
Download the CSV for 4000–9000 Å in 25 Å steps. Transmission and loss
are fractions. The summary gives the point-source loss at 5500 Å at
the **observed peak**, even when the requested transient missed the slit.
The red curve follows this peak. The dashed curve shows the same PSF
centred at every wavelength. CSV columns ending in `_observed_peak` use
the peak, while `_requested` uses the requested position. For OUTSIDE
placements the latter appears in a separate placement check. The
identification warning and photometry veto remain in force.

The acquisition also gives a broadband estimate for extended light.
Project the measured slit edges onto the open frame and compare sky-subtracted
counts inside the slit with all counts inside the same circular aperture
around the observed peak. The sky is the median in a 10–20″ annulus.
Fractional pixel coverage is included at both boundaries. The 1.0, 1.5
and 2.0″ radii show how the answer depends on the aperture. These fractions
include host light and any blended neighbours. They cannot establish a
total loss for a galaxy or an absolute flux correction for the spectrum.

1. Require a registered INSIDE or OUTSIDE acquisition, a consistent
   horizontal slit and ADC out. Measure the slit width from the sky
   profile of the through-slit image. Find a unique significant peak
   within 2″ of the central column. Use the fitted open-to-slit shift to
   locate its counterpart in the open frame. A quadratic fit to the
   central 5 × 5 pixels measures the unclipped peak. The signed offset
   increases with detector row. When extractions exist, require a unique
   trace within 0.8″ along the slit in detector coordinates and check
   coadd membership. Ambiguous matches suppress the estimate. A match
   establishes spatial consistency only.
2. Fit circular Moffat profiles with a local background plane to isolated
   Gaia stars in the open image. Exclude the central 10″ and reject
   saturated, faint, poorly fitted and discrepant sources. Require at
   least three stars. Report median seeing, median β and the median
   absolute deviation of stellar FWHMs. This scatter measures differences
   across the field and does not include subsequent seeing changes.
3. Use header airmass and sidereal time to sample five equal time bins.
   Project differential refraction onto the slit normal using
   sin(parallactic angle − directed slit PA). The WCS supplies the sign
   and [NOT FIELD](https://www.not.iac.es/instruments/alfosc/arbang.html)
   checks the axis modulo 180°. The calculation uses the geometry in
   [ESO's DAR guide](https://www.eso.org/sci/software/pyhdrl/pyhdrl-site/user/func/dar.html)
   with [ERFA refraction coefficients](https://raw.githubusercontent.com/liberfa/erfa/master/src/refco.c).
   Assume 760 hPa, 10 °C, 30% relative humidity and a 5500 Å reference
   for centring and seeing. Scale the measured FWHM by
   (X / X_acquisition)^0.6 × (λ / 5500 Å)^−0.2 using the
   [Kolmogorov approximation](https://www.hq.eso.org/sci/libraries/SPIE2016/9910-111.pdf#page=4).
4. Integrate the normalized circular Moffat along an infinitely long slit,
   then across its width. The marginal distribution is Student t with
   ν = 2β − 2 degrees of freedom and scale α / √ν for Moffat radius α.
   Average the resulting transmission over time. The JSON includes the
   star fits, geometry, atmosphere and curves under each exposure's
   `slit_loss`. Missing inputs or unsupported geometry can leave a
   `slit_loss_error` instead.

For a hypothetical high-airmass exposure with measured centring, use

```python
from scripts.slit_losses import slit_losses

model = slit_losses(
    [4000, 5500, 9000], width_as=0.988, seeing_as=1.0, beta=3.0,
    airmass=2.1, slit_pa_deg=0, parallactic_deg=60, offset_as=0.12,
)
print(model["transmission"], model["loss"])
```

For dithered data, supply each frame's own geometry and across-slit
offset. An along-slit dither alone does not move the image across the
slit. The automatic calculation assumes the acquisition offset persists
for the associated exposures. It excludes guiding drift, host light,
finite extraction apertures and losses in the calibration standard.
The original flux stays intact. Validate the wavelength dependence on
independently centred standards before using it for continuum fits.

### Calibration controls

Compare a pair of matched reductions or repeated observations of a standard.
Use the exact trace IDs in the catalogues.

```bash
# Split a flux difference into count and effective response changes.
python scripts/calibration_audit.py --compare old.fits new.fits \
  SPAT0247-SLIT0250-DET01 SPAT0248-SLIT0250-DET01 > response.json

# Test wavelength-dependent transmission against independent standard visits.
python scripts/calibration_audit.py \
  --standard raw_a.fits spec1d_a.fits SPAT0250-SLIT0250-DET01 \
  --standard raw_b.fits spec1d_b.fits SPAT0251-SLIT0250-DET01 > standards.json
```

The first command matches valid native samples of the same exposure within
1.8 Å, requiring S/N ≥3. It reports percentage changes in counts, flux and
flux per count. Check response ages and file digests in the log. A historic
filename alone cannot confirm the exact response bytes.

The second compares extinction-adjusted count rates for the same star in
eight continuum bands. It reports the median absolute deviation of each
ratio from unity after median normalisation, before and after division by
the predicted transmissions. This test assumes zero offset, a trace FWHM
seeing proxy and Moffat β = 3.4. Atmospheric and instrumental changes
also affect the comparison. Absolute throughput remains untested. The
command lists withheld inputs and never modifies a spectrum.

### Extraction and possible host light

- When the requested position falls outside the slit, the exposure row
  shows only **Outside slit**. Select the frame and expand **Outside slit**
  to see the other checks on the recorded light. The manifest retains
  the individual exposure diagnostics.
- Review S/N below 5 or missing, missing products, unverified slit placement,
  ambiguous traces and uncalibrated science extractions. For coadds, only
  the trace IDs recorded in HISTORY enter the member comparison. Separate
  curves preserve their masks and native wavelength grids.
- The extraction comparison shows optimal and boxcar spectra for the
  coadd inputs, or all traces before coaddition. In each spatial-profile
  band the ratio uses separate medians of at least 30 valid samples.
  The signed wing-to-core ratio uses mean sky-subtracted counts at
  12–24 pixels from the trace versus within 8 pixels. Review ratios above
  0.10 or boxcar deviations above 20% in at least two bands. Seeing,
  neighbouring sources and sky subtraction can also cause these flags.
- For an independently constrained point-source fit, follow
  [host extraction](host_photometry.md) and write trials under
  `QA/host/YYYY-MM-DD/`. Rebuild the log to see the experimental fit
  alongside its original extraction. The raw ID, target, trace and both
  FITS SHA-256 hashes must match. No seeing or target position is guessed.

### ZTF comparison

New acquisitions cache [public Fink alerts](https://doc.ztf.fink-broker.org/services/search/objectid/)
as `<target>_fink.json` alongside the pinned SVO photon profiles. The
log reads g and r AB difference photometry from this snapshot offline.
Public coverage can be sparser than previous private snapshots. Missing
epochs stay missing. To update the light curves for older nights or add
late observations, run

```bash
python scripts/nightly_log.py 2026-12-19 --refresh-photometry
```

Include the same root, output and acquisition-run options as for the original
build. This option performs network reads. It leaves the centroid of the
saved acquisition unchanged. To update placement, regenerate the
[acquisition](acquisition.md) as well. Keep the report and its cache
local. Acquisition `--offline` and ordinary log rebuilds perform no
photometry downloads.

The **Coadd − ZTF** section reports the magnitude differences and their
review flags once per combined spectrum. Negative differences mean the
spectrum is brighter than the interpolated ZTF difference photometry.
The photometric comparison uses the exposure-weighted midpoint of the
verified coadd members. The filter IDs, support, photon convention, XML
hashes, snapshot date, bracketing epochs, uncertainties and flags are in
the manifest. See [photometric conventions](host_photometry.md) for the
integration, coverage and timing rules. Withhold magnitude differences
if any contributor lacks confirmed in-slit acquisition. Never extrapolate
missing ZTF epochs. Review differences above 0.20 mag in either band
or 0.15 mag in g−r. Difference photometry and a host-inclusive spectrum
can differ even with accurate flux calibration.
