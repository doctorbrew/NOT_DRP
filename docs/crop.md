# Crop a single-extension ALFOSC image

Inspect the dimensions of extension 1 and its detector sections before choosing the crop. Bounds are zero-based, with exclusive upper limits, in the order x start, x stop, y start, y stop.

The legacy default `600 1700 0 1800` is outside a 500-pixel-wide spectroscopic image. For example, on a 500 × 2102 image, the following bounds retain columns 10 through 489 and rows 0 through 1799. Choose limits appropriate to the slit, calibrations and overscan in your data.

```bash
python scripts/trim_image.py --bounds 10 490 0 1800 frame.fits
```

The command creates `frame_trim.fits` alongside the original. It refuses to overwrite an existing output. It translates CRPIX and supported increasing rectangular detector and data sections. Reversed sections, unsupported transforms and inconsistent dimensions require review. Check the output WCS and detector sections before reduction. Keep derived crops separate from original calibration inputs.
