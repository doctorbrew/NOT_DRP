import os
from scripts import calibration_audit as ca
import json
from pathlib import Path
from astropy.io import fits

Q = Path(os.environ["DRP_OUTPUT"])
V = Path(os.environ["DRP_CONTROLS"])
records = []
reasons = []
comparisons = {}
provenance = {}
for r in json.loads((Q / "exposures.json").read_text()):
    if r["spec"]:
        try:
            provenance[r["file"]] = ca.provenance(r["spec"], Path(r["root"]))
        except Exception as exc:
            provenance[r["file"]] = str(exc)
    if r["role"] == "Science" and r["trace"]:
        for spec in (V / "runs" / r["day"]).glob(
            "sci/*/spec1d_" + r["file"][:-5] + "-*.fits"
        ):
            try:
                t = next(
                    t
                    for p, t in json.loads(
                        (V / "runs" / r["day"] / "masks.json").read_text()
                    )["inputs"]
                    if Path(p).name == spec.name
                )
                comparisons[r["file"]] = ca.compare_response(
                    r["spec"], spec, r["trace"], t
                )
            except Exception as exc:
                print(r["file"], repr(exc))
    if r["role"] != "Standard" or r["grism"] != "Grism_#4":
        continue
    spec = r["spec"]
    t = r["trace"]
    if not t:
        for p in (V / "runs" / r["day"]).glob(
            "sci/*STD*/spec1d_" + r["file"][:-5] + "-*.fits"
        ):
            with fits.open(p) as hd:
                tr = [
                    u.name
                    for u in hd
                    if u.name.startswith("SPAT")
                    and abs(u.header["SPAT_PIXPOS"] - 250) < 20
                ]
                if len(tr) == 1:
                    spec = p
                    t = tr[0]
    if not t:
        reasons.append([r["file"], "Missing trace"])
        continue
    try:
        records.append(ca.standard(r["raw"], spec, t))
    except Exception as exc:
        reasons.append([r["file"], str(exc)])
print(len(records), reasons[:5])
(Q / "calibration.json").write_text(
    json.dumps(
        dict(
            records=records,
            reasons=reasons,
            pairs=list(ca.repeat_standards(records)),
            comparison=comparisons,
            provenance=provenance,
        ),
        indent=2,
    )
)
