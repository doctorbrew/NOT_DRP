# NOT_DRP multi-night validation

Run from the checkout in the PypeIt 3.0.0 environment. The observing data,
catalogue caches, PypeIt reference configurations and generated QA are local.
Unit tests run without the archive. The integration checks need the original
ALFOSC archive and the staged control reductions, including their raw links.

## Archive checks

Use a new output directory. Set `DRP_CONTROLS` to the prepared validation
tree containing `screen`, `runs` and `controls`. Inventory uses the local
noon boundary, drops duplicate raw files after checking their hashes, and
keeps missing pairs and ambiguous traces visible. The legacy adapter works
on temporary copies of PypeIt 1.14 files.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NOT_DRP_OPEN_LOG=0
export DRP_ARCHIVE=../notreduce DRP_CONTROLS=QA/revalidation-20261226
export DRP_OUTPUT=QA/new-validation
mkdir "$DRP_OUTPUT"

python validation/inventory.py
# Optional public catalogue refresh before the offline pass
# DRP_FETCH=1 python validation/register.py
python validation/register.py
python validation/archive.py
python validation/replay.py
python validation/standards.py
python validation/injections.py
python validation/summarize.py
```

Preserve `catalogues/` to repeat the offline registration. The archive scan
fits spatial components and tests eligible flux and error arrays in memory.
Its `audit/` maps and `science.json` are validation evidence. Science products
for a specific observing night come from the nightly builder.

## Reference logs and raw reruns

Supply `$DRP_OUTPUT/roots.json` as a JSON mapping from ISO observing dates
to absolute reduction directories. The local reference set uses the ten
`runs/` in [controls.json](controls.json), three `controls/` for April 17
and June 13 and 15 of 2025, and the 2026-12-19 reduction. Reuse any reviewed
acquisition overrides under `$DRP_OUTPUT/acquisition/<date>/run-*` with
their matching cache. Each root must have its original raw inputs and
corresponding 1D and 2D products. Rebuild related dates after both logs exist
so each can read the other's verified evidence.

```bash
python validation/reports.py
python validation/reports.py 2025-06-13 2025-06-15
python validation/verify.py

# Use the December positive and off-slit controls to test explicit correction
DEC_ROOT=$(python -c 'import json,os; print(json.load(open(os.environ["DRP_OUTPUT"]+"/roots.json"))["2026-12-19"])')
python scripts/nightly_log.py 2026-12-19 --root "$DEC_ROOT" \
  --output "$DRP_OUTPUT/opt-in" --absolute-slit-loss
python validation/check_opt_in.py
```

The raw rerun uses the trusted relative paths in the staged `.pypeit`
files, frozen trace selections and input hashes. Allow space for the raw
reduction intermediates and the LaTeX-rendered pages. The two additional
controls require the April offset configuration and the December reduction.
The helpers defer automatic page refreshes and skip new telluric fits.
The reference page audit verifies saved telluric fits separately.

```bash
python validation/raw.py "$DRP_CONTROLS/runs" "$DRP_OUTPUT/raw"
python validation/extra_raw.py

# Register April using this run's reference cache
mkdir -p "$DRP_OUTPUT/raw/2025-04-17/QA/acquisition/2025-04-17/cache"
cp -R "$DRP_OUTPUT/catalogues/2025-04-17/." "$DRP_OUTPUT/raw/2025-04-17/QA/acquisition/2025-04-17/cache/"
(cd "$DRP_OUTPUT/raw/2025-04-17" && python "$PYTHONPATH/validation/invoke.py" acquisition raw/2025-04-17 --offline)
python validation/raw_checks.py
python validation/recovery.py

# Exercise fresh coadd provenance and automatic products together
python scripts/nightly_log.py 2026-12-19 --root "$DRP_OUTPUT/raw/2026-12-19" \
  --output "$DRP_OUTPUT/fresh-nightly"
python scripts/nightly_log.py 2026-12-19 --root "$DRP_OUTPUT/raw/2026-12-19" \
  --output "$DRP_OUTPUT/fresh-opt-in" --absolute-slit-loss
python validation/check_opt_in.py --fresh
```

`raw_checks.py` regenerates ASCII exports inside the new raw rerun tree
and verifies the local upload veto without contacting Fritz. Guarded recovery
trials live under `recovery/`. Mask convergence alone cannot establish
emission-line fidelity. Repeated standard-star comparisons measure normalized
shape consistency. They cannot establish an external absolute flux scale.
