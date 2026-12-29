import os
from scripts import coadd_qc as qc
from pypeit.spectrographs.util import load_spectrograph
from astropy.io import fits
from collections import defaultdict, Counter
import json, numpy as np
from pathlib import Path

q = Path(os.environ["DRP_OUTPUT"])
par = load_spectrograph("not_alfosc").default_pypeit_par()["coadd1d"]
groups = defaultdict(list)
for r in json.loads((q / "exposures.json").read_text()):
    if r["role"] == "Science" and r["trace"] and r["visit"]:
        groups[r["day"], r["target"], r["visit"]].append(r)
results = []
for g, rows in groups.items():
    item = dict(day=g[0], target=g[1], visit=g[2], files=[r["file"] for r in rows])
    results.append(item)
    if len(rows) < 2:
        item.update(reason="single exposure")
        continue
    arrays = [[], [], [], []]
    try:
        keys = set()
        for r in rows:
            with fits.open(r["spec"]) as h:
                keys.add(
                    tuple(
                        h[0].header[k]
                        for k in ("PYP_SPEC", "DISPNAME", "BINNING", "DECKER", "TARGET")
                    )
                )
                d = h[r["trace"]].data
                for dest, key in zip(arrays, ["WAVE", "FLAM", "FLAM_IVAR", "MASK"]):
                    dest.append(d["OPT_" + key].ravel().copy())
        if len(keys) != 1:
            raise ValueError("Setup mismatch")
        prep = qc.prepare(*arrays, par)
        stock = qc.replay(prep, par)
        trial, stable = qc.reject(prep, par, corrected=True)
        item.update(stock=stock, stable=stable, valid_pixels=int(trial[-1].sum()))
    except Exception as exc:
        item.update(reason=str(exc))
    print(g, item.get("reason", item.get("stable", {}).get("state")), flush=True)
(q / "replay.json").write_text(json.dumps(results, indent=2))
print(
    Counter(
        (a.get("stock", {}).get("state"), a.get("stable", {}).get("state"))
        for a in results
    )
)
