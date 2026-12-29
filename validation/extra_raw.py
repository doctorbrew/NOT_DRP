"""Check the December wrong-target control and April off-target dataset separately."""

from pathlib import Path
import os, json, shutil, subprocess, sys
from astropy.io import fits

out = Path(os.environ["DRP_OUTPUT"]).resolve()
roots = json.loads((out / "roots.json").read_text())
failed = False
for day, objects in [
    ("2026-12-19", ["ZTF26acmksep", "ZTF26acbwxbl", "STD-HD19445"]),
    ("2025-04-17", ["ZTF25aalximq", "STD-Feige34"]),
]:
    root = Path(roots[day])
    source = (
        root
        if day == "2026-12-19"
        else Path(os.environ["DRP_CONTROLS"]).resolve() / "screen" / day / "offset"
    )
    dest = out / "raw" / day
    dest.mkdir(exist_ok=False)
    for folder in ["sci", "sens", "QA", "calibs", "datasets"]:
        (dest / folder).mkdir()
    (dest / "raw").symlink_to(source / "raw")
    (dest / "etc").symlink_to(Path("etc").resolve())
    if source == root:
        (dest / "QA" / "acquisition").symlink_to(root / "QA" / "acquisition")
    status = {}

    def call(key, *args):
        with (dest / (key + ".log")).open("w") as stream:
            status[key] = subprocess.call(
                [
                    sys.executable,
                    Path(__file__).with_name("invoke.py").resolve(),
                    *args,
                ],
                cwd=dest,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        (dest / "results.json").write_text(json.dumps(status, indent=2))
        print(day, key, status[key], flush=True)
        return status[key] == 0

    for target in objects:
        ds = Path("datasets") / (day + "-" + target + ".pypeit")
        shutil.copyfile(source / ds, dest / ds)
        call(target, "reduce_checked", ds, "--spat", "248", "--no-acquisition")
    if status[objects[-1]] or not call(
        "response", "create_sensfunc", day, "--standard", objects[-1][4:]
    ):
        failed = True
        continue
    for target in objects[:-1]:
        if status[target]:
            continue
        ds = Path("datasets") / (day + "-" + target + ".pypeit")
        spectra = sorted((dest / "sci" / ds.stem).glob("spec1d*.fits"))
        if not call(
            "flux-" + target,
            "apply_fluxcal",
            "--sensfile",
            next((dest / "sens").glob("*.fits")),
            *spectra
        ):
            continue
        names = []
        for path in spectra:
            with fits.open(path) as hd:
                matches = [
                    o.name
                    for o in hd
                    if o.name.startswith("SPAT")
                    and abs(o.header["SPAT_PIXPOS"] - 248) < 4
                ]
                if len(matches) == 1:
                    names.extend(["--trace", matches[0]])
        coadd = target + "_combine.fits"
        if len(names) == 2 * len(spectra) and call(
            "coadd-" + target,
            "combine_spectra",
            "--no-telluric",
            "-o",
            coadd,
            *names,
            *spectra
        ):
            call("export-" + target, "convert_spec1d", coadd, ds, "--no-plot")
    failed |= any(status.get("export-" + name) != 0 for name in objects[:-1])
sys.exit(int(failed))
