# ALFOSC host extraction and ZTF checks

Both commands are optional diagnostics for positive-continuum spectra. They create new files and leave the input spectra unchanged. No photometric scale is applied.

## Separate a point source from extended emission

Start with a flux-calibrated PypeIt spec1d and its original spec2d from the same unbinned ALFOSC Grism 4 reduction. Verify the transient position independently. Supply the exact trace ID and the stellar seeing FWHM in spatial pixels near 6000 Å. An acquisition image is a proxy for the seeing during the integration. A broadened galaxy trace is unsuitable as a seeing measurement.

```bash
python scripts/host_extract.py "$SPEC1D" "$SPEC2D" "$TRACE" trial.fits --fwhm 6.0
```

Per wavelength row, the code fits a Moffat point source with FWHM proportional to wavelength to the power −0.2, a broader Gaussian at the supplied trace and a linear residual sky across ±32 pixels. The defaults are beta 3.4, host FWHM 32 pixels and point offset zero. Use `--beta`, `--host-width` and `--offset` to test independently justified alternatives. An unresolved nucleus, a trace centred on the host or a mismatch in seeing can bias the inferred point flux.

The fit uses SCIIMG minus SKYMODEL with IVARMODEL weights, rejecting nonzero BPMMASK pixels and samples more than 1 Å from the selected wavelength. OPT_FLAM divided by OPT_COUNTS transfers the existing calibration. Only valid OPT rows in 3500–9300 Å are considered. Each fit needs at least 65% spatial coverage and 65% integrated PSF coverage. Unconstrained rows carry zero inverse variance. Negative point fluxes remain signed.

The QAONLY FITS contains POINT, the eight perturbations NARROW/BROAD (±15% seeing), COMPACT/EXTENDED (×0.8/1.25 host width), LEFT/RIGHT (±1 pixel), CONSTANT/QUADRATIC (background degree 0 or 2), and ORIGINAL for the matched optimal extraction. Flux is in 10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹ and ivar is in the inverse squared units. Variance assumes a fixed profile and diagonal noise. The fitted host peak, sky intercept and sky gradient use detector counts per spatial pixel and the corresponding slope. They are nuisance parameters. The quadratic trial also stores the curvature coefficient. Each fit records the host peak variance and the covariance of calibrated point flux with the native host peak. POINT header keys INJ85, INJ100 and INJ115 give median fractional recovery of a 1000-count point source injected into the actual rows with 85%, 100% and 115% of the assumed seeing. The fixed-weight differences test sensitivity to profile mismatch. Exact recovery for a matching profile is an algebra check. These files are for review only and should stay out of automatic uploads.

## Compare with independent photometry

Supply a Fritz photometry list or data envelope requested in AB magnitudes, or a CSV with obj_id, instrument_name, filter, mjd, mag, magerr, magsys and optional origin. The exact FITS TARGET must match obj_id. Use ZTF difference photometry for transient-only comparisons. A coadd retaining galaxy light may differ strongly from this reference.

```bash
python scripts/photometry_qc.py trial.fits photometry.json QA/filters trial.json --download-filters
python scripts/photometry_qc.py combined.fits photometry.json QA/filters coadd.json --mid-mjd "$MIDPOINT"
```

Only the explicit download option permits fetching missing XML profiles. The requests send filter IDs only. For offline use supply the unchanged SVO VERB=2 XML responses in the filter directory. The script verifies SHA-256, exact filter IDs, photon convention and wavelength units. The [ZTF g](https://svo2.cab.inta-csic.es/theory/fps/index.php?id=Palomar%2FZTF.g) and [ZTF r](https://svo2.cab.inta-csic.es/theory/fps/index.php?id=Palomar%2FZTF.r) profiles were pinned on 19 December 2026. A changed response requires review.

For coadds use the exposure-weighted mean of the input midpoints in MJD UTC. For single-exposure trials the script computes the midpoint from MJD and EXPTIME. Detections within 13 days require S/N ≥ 5 by magnitude error. Within three seconds, alert forced photometry takes precedence over other forced measurements and ordinary alerts. The code averages in flux by integer MJD with inverse variance weights, then linearly interpolates bracketing fluxes. It also checks linear magnitude, shape-preserving cubic interpolation in flux and magnitude and, when available, a four-night quadratic in magnitude.

The synthetic calculation uses 3631 Jy for zero AB and evaluates the photon integral on a 0.25 Å grid. It requires both passband edges. Intervals above 12 Å are flagged and their interpolated contribution is reported separately. A gap above 50 Å or over 3% missing flat-AB response blocks that band. No masked samples are restored in the FITS.

## Interpret the JSON

Ratios are spectrum divided by photometry. Magnitude and g−r residuals are spectrum minus photometry. Thresholds are provisional review criteria for these data. A successful command means that a report was written. Inspect its status and flags before using the spectrum.

- **incomplete** means at least one band lacks a usable spectrum or photometric reference. No temporal extrapolation is performed.
- **sparse_timing** means the bracket spans more than three days (adjust with `--max-days`) or time models disagree by more than 0.15 mag.
- **flux_mismatch** and **colour_mismatch** use 0.20 mag in either band and 0.15 mag in g−r. **check_calibration** calls for investigation if other checks have not identified a confounder. It cannot establish calibration failure.
- **probable_host_contamination** requires the original extraction to exceed 1.5 times the transient flux in both bands and the spatial fit to remove over 30% in both. This flag concerns the original blend. The point component may still contain galaxy light.
- **spatial_model_sensitive** means a model range above 0.20 mag. Median reduced chi-square above two, weak spectra, masked intervals and unusable variants also trigger review. Experimental extractions never pass automatically.
