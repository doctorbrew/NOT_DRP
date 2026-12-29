"""Reproduce the two-exposure guard on the fresh reductions in a separate directory."""

from pathlib import Path
import json, os
from astropy.io import fits
from scripts.coadd_qc import read_replay, stabilize

q = Path(os.environ["DRP_OUTPUT"]).resolve()
dest = q / "recovery"
dest.mkdir(exist_ok=True)
reports = []
for record in json.loads((q / "raw_checks.json").read_text()):
    day, target = record["day"], record["target"]
    root = q / "raw" / day
    stock = root / (target + "_combine.fits")
    paths = json.loads(Path(str(stock) + ".rejection.json").read_text())["inputs"]
    inputs = [(next(root.glob("sci/*/" + n)), t) for n, t, _ in paths]
    status = read_replay(inputs, stock)
    row = dict(day=day, target=target, stock=status["state"])
    reports.append(row)
    if status["state"] != "cycle" or len(inputs) != 2:
        continue
    path = dest / (day + "-" + target + ".fits")
    if not stabilize(inputs, path, overwrite=True, spike_guard=True):
        raise ValueError(path)
    h = fits.getheader(path)
    if not h["SPIKEGRD"] or h["REJMODE"] != "STICKY":
        raise ValueError(path)
    row.update(
        passes=h["REJPASS"],
        spikes=len(json.loads(h["SPIKES"])),
        rejected=len(json.loads(h["REJFINAL"])),
    )
    print(day, target, row["passes"], row["spikes"], flush=True)
(q / "recovery.json").write_text(json.dumps(reports, indent=2))
