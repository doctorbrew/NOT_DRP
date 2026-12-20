# NOT/ALFOSC Data Reduction Pipeline

This data reduction pipeline is set on top of [PypeIt](https://pypeit.readthedocs.io/en/develop/index.html). It was originally developed by [Tassio Schweyer](https://gitlab.com/welterde/pypeit_alfosc_env) and since then modified and expanded.

# Installation

Install a python 3 environment for pypeit. For instance, using pipenv and python3

> pipenv install

Or using anaconda

> conda install -c conda-forge pypeit

Also install `astropy`, `ccdproc`, `click` and `jinja2`. Copy `misc.py`, `plotsettings.py` and `standard_libraries.py` to your standard python libary folder. Also install `dfits` and `fitsort`.

# Usage

All commands need to be executed with the current working directory being in the top directory of this git repository (directory where this README is located).

## Prepare observations

If you download data from the cloud storage, store the data in `raw`and do

>(pipenv run) scripts/prepare_dataset.py 2020-07-07

This unpacks the archive and create the summary file `head.info` with all relevant header information. The file will be opened with Visual Studio. If you want to remove the archive or unnecessary directories, add the option `--cleanup`.

If you retrieve data from the archive

>Download data (science + calib) to raw/2020-07-07/

Generate the PypeIt parameter files

> (pipenv run) scripts/create_datasets.py 2020-07-07

This will create the relevant datasets for science and standards in datasets. Use the option `--overwrite` if you want to overwrite the previous instance.

Notes:
* This steps is also needed for PyNOT.

## Reducing all datasets

> (pipenv run) run_pypeit datasets/2020-07-07-STD-SP2209+178.pypeit

(same for each dataset)

If you want to process multiple data sets at ones do 

>ls dataset/2020-07-07-*.pypeit | xargs -P 8 -n 1 run_pypeit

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

If the sky fit fails, inspect the 2D frame and select object-free regions.
For a failed science sky fit, first try `--sky-spacing 1.0` in a fresh
directory with the original dataset. If the slit is heavily masked, add
`--sky-regions 5:42,58:95` **only** if those slit percentages are clear of
sources. These ranges were tested for one central target. The runner never
guesses sky regions or overwrites an earlier attempt. Keep the failed logs
and check the new sky residuals and traces before calibration.

The checks require increasing optimal wavelengths, positive median S/N,
at least 90% usable samples within 4000–9000 Å and coverage of at least
45 of 50 intervals of 100 Å. They flag more than 10% of usable optical
samples below −5σ, even with a positive median. Bright standards also
require median S/N above 10 and a median absolute sky to object count
ratio of at most 10%. These provisional checks assume a positive continuum.

Notes:
* The wavelength calibration is in [vacuum](https://pypeit.readthedocs.io/en/release/calibrations/wave_calib.html).
* Sometimes a flat is missing resulting in crashing `PypeIt`. You can use the flat from a different object. Open the relevant parameter files and copy the line with the frame type `trace,illumflat,pixelflat`.
* Do not mix arc of different objects. There is a noticeable flexure in the optical path, resulting in a wavelength shift.
* From the PypeIt Manual: 
  >Whenever you upgrade PypeIt, beware that this may include changes to the output file data models. These changes are not required to be backwards-compatible, meaning that, e.g., pypeit_show_2dspec may fault when trying to view spec2d* files produced with your existing PypeIt version after upgrading to a new version. The best approach is to always re-reduce data you’re still working with anytime you update PypeIt.

## Creating sensitivity function

This will automatically match all standard star targets that were reduced (or try to anyway).

> (pipenv run) scripts/create_sensfunc.py 2020-07-07

This will create a new sensitivity file for the MJD and place it into sens. Use the option `--overwrite` if you want to overwrite the previous instance.

If you want to inspect the sensitivity function at a later stage do

> (pipenv run) scripts/plot_sens.py sens/59038.2281.fits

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

> (pipenv run) pypeit_show_1dspec sci/*/spec1d_ALDg070110-ZTF20abfehpe_ALFOSC_2020Jul08T000441.463.fits --flux

To plot SNR over wavelength for a spec
> (pipenv run) scripts/plot_snr.py sci/*/spec1d_ALDg070088-ZTF18acqugen_ALFOSC_2020Jul07T221416.630.fits

Notes:
* If more than one object was identified, use the option `--exten ` to choose object of interest.


## Combining spectra

> (pipenv run) scripts/combine_spectra.py -o ztf20aau_combine.fits sci/2020-07-07-ZTF20aauoktk/spec1d_ALDg07009*.fits

Will combine the spec1d frames into the destination file specified with `-o`

If multiple spectra are extracted, the script will automatically select the trace closest to pixel 250. You can manually select the trace using the keyword `--objid <number>`. The ID should be taken from the table shown on your screen.

Use the option `--overwrite` if you want to overwrite the previous instance.

For local ALFOSC Grism 4 validation with PypeIt 3.0.0, use explicit trace
names from each catalogue to inspect rejection cycles.

```bash
python scripts/coadd_qc.py --input first.fits SPAT0248-SLIT0250-DET01 \
  --input second.fits SPAT0249-SLIT0250-DET01 --report masks.json
```

The report follows the default mask updates until a repeat or 20 passes,
including oscillating input wavelengths and zero-based pixel indices.

The command only writes a new JSON report. It leaves the spectra and
coaddition settings unchanged. Use flux-calibrated optimal extractions
of the same target and setup. The stock replay follows the PypeIt 3.0.0
defaults beyond the normal five passes to diagnose the rejection masks.
A single input reports `single`. A repeated, unchanged mask gives `stable`,
a longer repetition gives `cycle`, and no repetition within 20 passes gives
`limit`. Exposure numbers follow the input order starting at one. Inspect
the affected wavelengths in the individual spectra before measuring lines.

Compare a flux-calibrated coadd with independent ZTF photometry using the [photometry quality checks](docs/photometry_qc.md).

## Converting to ASCII

> (pipenv run) scripts/convert_spec1d.py sci/2020-07-07-ZTF20aauoktk/spec1d_ALDg07009.fits datasets/2020-07-07-ZTF20aauoktk.pypeit

Will create four text files `spec1d_ALDg07009_*.ascii` with different cut-offs in the blue. The default values are 3000, 3250, 3500, 3850 and 4000 Å. The last value can be tweaked with the keyword `--wlen-min`. The text file contain a crude header about the observation. In addition, a figure called `spec1d_ALDg07009*.pdf` is created.

The routine has two optional arguments `--obs-name` and `--red-name` to specify who performed the observations and who reduced the data. Write the name or list of names in quotation marks, e.g., `"John Doe"` or `"Jane Doe, John Doe"`.

If multiple spectra are in the final fits file, the script will automatically select the trace closest to pixel 250. You can manually select the trace using the keyword `--objid <number>`. The ID should be taken from the table shown on your screen.


## Upload to Fritz

Open `scripts/upload_fritz_pypeit.ipynb` and follow the instructions. To run this script you need to have an upload token. The file `scripts/upload_fritz_pynot.ipynb` is for spectra reduced with PyNOT.

In case multiple spectra were extracted one has to select the correct one with `--objid <number>` (it will print a table of options). The relevant columns look like this `SPAT0130-SLIT0250-DET01`.

Notes:
* If you want to upload a host spectrum, change the keyword `type` from to `source` to `host` the `data` dictionary.
  
# Photometry

Use [PyNOT](https://github.com/jkrogager/PyNOT) for that. I still need to write the documentation for doing aperture photometry and image subtraction.
