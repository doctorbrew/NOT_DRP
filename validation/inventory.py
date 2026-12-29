import os
from scripts import nightly_log as log, acquisition
from pathlib import Path
from collections import Counter
import datetime, json, hashlib

V = Path(os.environ["DRP_CONTROLS"])
A = Path(os.environ["DRP_ARCHIVE"])
Q = Path(os.environ["DRP_OUTPUT"])
rows = {}
nights = []
sources = {
    f.parent.parent.parent.name: f
    for f in (V / "screen").glob("*/default/raw/????-??-??")
}
sources.update(
    {
        f.name: f
        for f in A.glob("*/raw/????-??-??")
        if f.is_dir() and f.name not in sources
    }
)
for folder, raw in sorted(sources.items()):
    day = raw.name
    root = A / folder
    issues = []
    if not any(p.is_file() for p in raw.glob("A*.fits")):
        root = next(
            (
                x
                for x in [V / "controls" / day, V / "runs" / day]
                if (x / "raw" / day).is_dir()
            ),
            root,
        )
        raw = root / "raw" / day
    if not any(p.is_file() for p in raw.glob("A*.fits")):
        nights.append(
            dict(
                folder=folder,
                day=day,
                raw=str(raw),
                counts={},
                issues=["Empty raw directory"],
            )
        )
        continue
    frames, counts, _ = log.inventory(raw, issues)
    log.extractions(root, day, frames, issues)
    panels = log.products(root, frames, issues, [])
    visits = {
        h["FILENAME"]: pair[1]["FILENAME"] if pair else None
        for pair, hh, _ in acquisition.visits(raw)
        for h in hh
    }
    nights.append(
        dict(folder=folder, day=day, raw=str(raw), counts=dict(counts), issues=issues)
    )
    for n, f in frames.items():
        night = (
            (datetime.datetime.fromisoformat(f["utc"]) - datetime.timedelta(hours=12))
            .date()
            .isoformat()
        )
        if day != night:
            continue
        t = [k for k, v in f["traces"].items() if v["used"]] or list(f["traces"])
        if f["role"] == "Standard":
            t = [k for k, v in f["traces"].items() if abs((v["pos"] or 0) - 250) < 20]
        row = dict(
            root=str(root),
            day=day,
            folder=folder,
            file=n,
            target=f["target"],
            grism=f["grism"],
            role=f["role"],
            raw=str(f["raw"]),
            sha=hashlib.sha256(f["raw"].read_bytes()).hexdigest(),
            spec=str(f["spec"] or ""),
            image=str(f["image"] or ""),
            trace=t[0] if len(t) == 1 else None,
            visit=visits.get(n),
            version=f["version"],
        )
        if n in rows:
            if rows[n]["sha"] != row["sha"]:
                raise ValueError(f"Different raw files share the name {n}")
            if rows[n]["trace"] or not row["trace"]:
                continue
        rows[n] = row
    print(folder, len(frames), flush=True)
(Q / "inventory.json").write_text(json.dumps(nights, indent=2))
(Q / "exposures.json").write_text(json.dumps(list(rows.values()), indent=2))
print(Counter((r["role"], bool(r["spec"]), bool(r["trace"])) for r in rows.values()))
