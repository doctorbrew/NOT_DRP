# ALFOSC synthetic photometry and ZTF quality checks

Use a flux-calibrated PypeIt ALFOSC coadd in the observer frame. The command writes a new JSON report and leaves the spectrum unchanged. It requires Python 3, NumPy, SciPy and Astropy. Install requests to download missing profiles. Set MIDPOINT to the exposure-weighted midpoint in MJD UTC and choose a fresh report filename.


Supply a Fritz photometry list or data envelope requested in AB magnitudes, or a CSV with obj_id, instrument_name, filter, mjd, mag, magerr, magsys and optional origin. The exact FITS TARGET must match obj_id. Use ZTF difference photometry for transient-only comparisons. A coadd retaining galaxy light may differ strongly from this reference.

```bash
python scripts/photometry_qc.py combined.fits photometry.json QA/filters coadd.json --mid-mjd "$MIDPOINT" --download-filters
```

Only the explicit download option permits fetching missing XML profiles. The requests send filter IDs only. For offline use supply the unchanged SVO VERB=2 XML responses in the filter directory. The script verifies SHA-256, exact filter IDs, photon convention and wavelength units. The [ZTF g](https://svo2.cab.inta-csic.es/theory/fps/index.php?id=Palomar%2FZTF.g) and [ZTF r](https://svo2.cab.inta-csic.es/theory/fps/index.php?id=Palomar%2FZTF.r) profiles were pinned on 19 December 2026. A changed response requires review.

For coadds use the exposure-weighted mean of the input midpoints in MJD UTC. For a pre-existing QAONLY trial file the script computes the midpoint from MJD and EXPTIME. Detections within 13 days require S/N ≥ 5 by magnitude error. Within three seconds, alert forced photometry takes precedence over other forced measurements and ordinary alerts. The code averages in flux by integer MJD with inverse variance weights, then linearly interpolates bracketing fluxes. It also checks linear magnitude, shape-preserving cubic interpolation in flux and magnitude and, when available, a four-night quadratic in magnitude.

The synthetic calculation uses 3631 Jy for zero AB and evaluates the photon integral on a 0.25 Å grid. It requires both passband edges. Intervals above 12 Å are flagged and their interpolated contribution is reported separately. A gap above 50 Å or over 3% missing flat-AB response blocks that band. No masked samples are restored in the FITS.

## Interpret the JSON

Ratios are spectrum divided by photometry. Magnitude and g−r residuals are spectrum minus photometry. Thresholds are provisional review criteria for these data. A successful command means that a report was written. Inspect its status and flags before using the spectrum.

- **incomplete** means at least one band lacks a usable spectrum or photometric reference. No temporal extrapolation is performed.
- **sparse_timing** means the bracket spans more than three days (adjust with `--max-days`) or time models disagree by more than 0.15 mag.
- **flux_mismatch** and **colour_mismatch** use 0.20 mag in either band and 0.15 mag in g−r. **check_calibration** calls for investigation if other checks have not identified a confounder. It cannot establish calibration failure.

The following spatial checks require a separate QAONLY FITS product with POINT, ORIGINAL and perturbed extractions. Standard PypeIt coadds alone cannot establish host contamination.

- **probable_host_contamination** requires the original extraction to exceed 1.5 times the transient flux in both bands and the spatial fit to remove over 30% in both. This flag concerns the original blend. The point component may still contain galaxy light.
- **spatial_model_sensitive** means a model range above 0.20 mag. Median reduced chi-square above two, weak spectra, masked intervals and unusable variants also trigger review. Experimental extractions never pass automatically.
