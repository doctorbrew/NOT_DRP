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
Archive preparation also needs the external `unzip`, `dfits`, and `fitsort` commands.

PypeIt 3.0 is the supported target for single-exposure coaddition and PCA telluric
correction. Keep older PypeIt environments for existing reductions; upgrading the
engine does not upgrade the data model of previously reduced FITS files.

# Usage

All commands need to be executed with the current working directory being in the top directory of this git repository (directory where this README is located).

## Prepare observations

If you download data from the cloud storage, store the data in `raw`and do

>scripts/prepare_dataset.py 2020-07-07

This unpacks the archive and create the summary file `head.info` with all relevant header information. The file will be opened with Visual Studio. If you want to remove the archive or unnecessary directories, add the option `--cleanup`.

If you retrieve data from the archive

>Download data (science + calib) to raw/2020-07-07/

Generate the PypeIt parameter files

> scripts/create_datasets.py 2020-07-07

This will create the relevant datasets for science and standards in datasets. Use the option `--overwrite` if you want to overwrite the previous instance.

Notes:
* This steps is also needed for PyNOT.

## Reducing all datasets

> run_pypeit datasets/2020-07-07-STD-SP2209+178.pypeit

(same for each dataset)

If you want to process multiple data sets at ones do 

>ls datasets/2020-07-07-*.pypeit | xargs -P 8 -n 1 run_pypeit

The parameter `P` controls the number of parallel sessions.

Notes:
* The wavelength calibration is in [vacuum](https://pypeit.readthedocs.io/en/release/calibrations/wave_calib.html).
* Sometimes a flat is missing resulting in crashing `PypeIt`. You can use the flat from a different object. Open the relevant parameter files and copy the line with the frame type `trace,illumflat,pixelflat`.
* Do not mix arc of different objects. There is a noticeable flexure in the optical path, resulting in a wavelength shift.
* From the PypeIt Manual: 
  >Whenever you upgrade PypeIt, beware that this may include changes to the output file data models. These changes are not required to be backwards-compatible, meaning that, e.g., pypeit_show_2dspec may fault when trying to view spec2d* files produced with your existing PypeIt version after upgrading to a new version. The best approach is to always re-reduce data you’re still working with anytime you update PypeIt.

## Creating sensitivity function

This will automatically match all standard star targets that were reduced (or try to anyway).

> scripts/create_sensfunc.py 2020-07-07

This will create a new sensitivity file for the MJD and place it into sens. Use the option `--overwrite` if you want to overwrite the previous instance.

If you want to inspect the sensitivity function at a later stage do

> scripts/plot_sens.py sens/59038.2281.fits

Notes:
* Inspect the flux calibration very carefully. The regions at ~4000 Å and >9000 Å can be challenging. To tweak the flux calibration, modify the options `polyorder`, `hydrogen_mask_wid` in `etc/sensfunc.par`.

## Flux calibrating spectra

This will automatically search for the correct sens file in the sens dir and apply it to the spectra.

> scripts/apply_fluxcal.py sci/2020-07-07-*/spec1d*.fits

If you have multiple objects, you can speed this up via

>ls sci/2020-07-07-ZTF*/spec1d*fits | xargs -P 1 -n 1 scripts/apply_fluxcal.py

Notes:
* Do not increase the value of `P`!

## Inspecting spectra

> pypeit_show_1dspec sci/*/spec1d_ALDg070110-ZTF20abfehpe_ALFOSC_2020Jul08T000441.463.fits --flux

To plot SNR over wavelength for a spec
> scripts/plot_snr.py sci/*/spec1d_ALDg070088-ZTF18acqugen_ALFOSC_2020Jul07T221416.630.fits

Notes:
* For `plot_snr.py`, use `--objid` to select the FITS extension (default: 1).


## Combining spectra

> scripts/combine_spectra.py -o ztf20aau_combine.fits sci/2020-07-07-ZTF20aauoktk/spec1d_ALDg07009*.fits

Will combine the spec1d frames into the destination file specified with `-o`

One input exposure is also accepted with PypeIt 3.0. It follows PypeIt's normal
coadd path and produces its standard output format, including pixel masks.
`scripts/combinenew_spectra.py` is a compatibility entry point to the same command.
PypeIt 1.14 rejects single-exposure coaddition and is not supported for that path.

If multiple spectra are extracted, the script will automatically select the trace closest to pixel 250. You can manually select the trace using the keyword `--objid <number>`. The ID should be taken from the table shown on your screen.

Use the option `--overwrite` if you want to overwrite the previous instance.

## Telluric correction

After flux calibration and coaddition, use the PCA configuration with PypeIt 3.0:

```bash
pypeit_tellfit combined.fits -t telluric_ALFOSC.par
```

The configuration fits a polynomial continuum over 6000–9000 Å. Its
`resln_guess` is unset, so PypeIt estimates the initial resolving power from
sampling. A measured value must be dimensionless `wavelength / FWHM`, with both
quantities in the same units. The first run may download the named telluric model.
Parameter parsing is tested; the tuning still needs inspection on your spectra.

## Converting to ASCII

> scripts/convert_spec1d.py sci/2020-07-07-ZTF20aauoktk/spec1d_ALDg07009.fits datasets/2020-07-07-ZTF20aauoktk.pypeit

Will create five text files `spec1d_ALDg07009_*.ascii` with different cut-offs in the blue. The default values are 3000, 3250, 3500, 3850 and 4000 Å. The last value can be tweaked with the keyword `--wlen-min`. Rows are sorted by wavelength, bad pixels are excluded, and uncertainties are computed from inverse variance. The text files contain observation metadata. In addition, a figure called `spec1d_ALDg07009*.pdf` is created.

The routine has two optional arguments `--obs-name` and `--red-name` to specify who performed the observations and who reduced the data. Write the name or list of names in quotation marks, e.g., `"John Doe"` or `"Jane Doe, John Doe"`.

If multiple spectra are in the final fits file, the script will automatically select the trace closest to pixel 250. You can manually select the trace using the keyword `--objid <number>`. The ID should be taken from the table shown on your screen.


## Upload to Fritz

Launch `jupyter lab` from the repository root in the `not-drp` environment and
open `upload_fritz_avinash.ipynb`. Set the data directory, observing date, target,
and file index. Use `fritz_object_name` if the Fritz/ZTF identifier differs from
the name recorded in the spectrum. The `NEW` and `diffTNSZTF` variants are retained
for existing workflows; the main notebook includes their group lookup and alias
handling. `scripts/upload_fritz_pynot.ipynb` is for spectra reduced with PyNOT.

Authentication reads `os.environ["FRITZ_TOKEN"]`. Make that environment variable
available before starting Jupyter; never paste credentials into notebook cells.
The selected file supplies both upload contents and metadata. Both `KEY=value`
and `KEY: value` metadata formats are accepted. Inspect the recipient groups and
attribution before confirming an upload. Notebook outputs are cleared in the
repository; clear them again before committing executed notebooks.

In case multiple spectra were extracted one has to select the correct one with `--objid <number>` (it will print a table of options). The relevant columns look like this `SPAT0130-SLIT0250-DET01`.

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

The focused checks use synthetic spectra and mocked Fritz requests. They do not
reduce observing data, fit tellurics, generate plots, or upload spectra.

See [CHANGELOG.md](CHANGELOG.md) for the imported changes and the
[audit status and illustrations](docs/audit/README.md) for findings that remain
open. This update does not resolve the entire original audit.
