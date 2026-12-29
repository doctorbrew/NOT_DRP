"""Re-export fresh coadds with acquisition evidence and verify input hashes locally."""

from pathlib import Path
import hashlib, json, os, subprocess, sys, tempfile, shutil
from astropy.io import fits
from scripts import coadd_qc, calibration_audit, fritz_upload

q = Path(os.environ["DRP_OUTPUT"]).resolve()
roots = json.loads((q / "roots.json").read_text())
controls = json.loads(Path(__file__).with_name("controls.json").read_text())
cases = {d: [pair[0]] for d, pair in controls.items()}
cases.update(
    {"2025-04-17": ["ZTF25aalximq"], "2026-12-19": ["ZTF26acmksep", "ZTF26acbwxbl"]}
)
archive = {r["file"]: r for r in json.loads((q / "exposures.json").read_text())}


def check(day, target):
    root = q / "raw" / day
    acq = root / "QA" / "acquisition"
    saved = q / "acquisition" / day
    if not acq.exists():
        if next(saved.glob("run-*"), None):
            acq.mkdir()
            (acq / day).symlink_to(saved)
        else:
            acq.symlink_to(Path(roots[day]) / "QA" / "acquisition")
    coadd = root / (target + "_combine.fits")
    paths = json.loads(Path(str(coadd) + ".rejection.json").read_text())["inputs"]
    inputs = [(next(root.glob("sci/*/" + n)), t) for n, t, _ in paths]
    replay = coadd_qc.read_replay(inputs, coadd)
    info = {}
    for path, trace in inputs:
        name = fits.getheader(path)["FILENAME"]
        response = calibration_audit.provenance(path, root)
        if not response or not response.get("verified"):
            raise ValueError(f"{path} response unverified")
        rec = info[name] = dict(response=response, trace=trace)
        old = archive.get(name)
        if old and old["trace"]:
            try:
                rec["comparison"] = calibration_audit.compare_response(
                    old["spec"], path, old["trace"], trace
                )
            except (KeyError, ValueError) as exc:
                rec["unavailable"] = str(exc)
    with (root / ("audit-" + target + ".log")).open("w") as stream:
        subprocess.run(
            [
                sys.executable,
                Path(__file__).with_name("invoke.py").resolve(),
                "convert_spec1d",
                coadd.name,
                "datasets/" + day + "-" + target + ".pypeit",
                "--no-plot",
            ],
            cwd=root,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    file = root / (coadd.stem + "_3850.ascii")
    meta = dict(
        line[2:].split("=", 1)
        for line in file.read_text().splitlines()
        if line.startswith("# ") and "=" in line
    )
    if (
        meta["SPEC_SHA256"] != hashlib.sha256(coadd.read_bytes()).hexdigest()
        or meta["REQUESTED"] != target
        or "ACQ_SHA256" not in meta
    ):
        raise ValueError(file)
    for i, name in enumerate(info):
        if (
            meta["RAW_SHA256_" + str(i)]
            != hashlib.sha256((root / "raw" / day / name).read_bytes()).hexdigest()
        ):
            raise ValueError(name)
    if target in ("ZTF26acbwxbl", "ZTF25aalximq"):
        if meta["UPLOAD"] != "BLOCKED" or meta["OBJECT"] != "UNIDENTIFIED":
            raise ValueError(meta)
        with tempfile.TemporaryDirectory() as tmp:
            renamed = Path(tmp) / "renamed.ascii"
            shutil.copyfile(file, renamed)
            try:
                fritz_upload.read_upload_spectrum(renamed)
            except ValueError as exc:
                if "blocked" not in str(exc):
                    raise
            else:
                raise ValueError("Off-slit upload accepted")
    elif target == "ZTF26acmksep":
        if meta["UPLOAD"] != "MATCHED":
            raise ValueError(file)
        fritz_upload.read_upload_spectrum(file)
    return dict(
        day=day,
        target=target,
        inputs=info,
        mask=replay["state"],
        upload=meta["UPLOAD"],
        placement=meta["PLACEMENT"],
    )


reports = []
for day in sys.argv[1:] or cases:
    for target in cases[day]:
        report = check(day, target)
        print(day, target, report["mask"], report["upload"], flush=True)
        reports.append(report)
if len(sys.argv) == 1:
    (q / "raw_checks.json").write_text(json.dumps(reports, indent=2))
