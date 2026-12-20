# Import an ALFOSC night

Place the original ZIP at `raw/YYYY-MM-DD.zip`, then run from the repository root

```bash
python scripts/prepare_dataset.py 2025-03-23
```

The importer uses Astropy and Python's ZIP reader to stage `A*.fits` files from the dated `alfosc/` and `alfosc/calib/` directories. It writes the flattened files and a fixed-width `head.info` inventory to a new `raw/YYYY-MM-DD/` directory. Open the inventory in your preferred editor. No external extraction or inventory utilities are required.

Keep the original ZIP by default. The optional `--cleanup` deletes it only after publication and only when every file was imported. Additional files cause the archive to be retained. An existing destination, duplicate basename or unreadable FITS header stops the import. Check the original archive before retrying.
