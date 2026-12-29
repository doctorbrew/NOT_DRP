"""Summarise archive coverage, including unresolved exposures and correlated pairs."""

from collections import Counter
import csv, json, os
from pathlib import Path
from statistics import median

q = Path(os.environ["DRP_OUTPUT"])


def load(name):
    return json.loads((q / (name + ".json")).read_text())


obs = load("exposures")
records = load("science")
visits = load("registration")
daylist = sorted({n["day"] for n in load("inventory") if n["counts"]})
with (q / "nights.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "day",
            "science_headers",
            "measured",
            "missing_pair",
            "ambiguous",
            "decomposition",
            "host_supported",
            "slit_tested",
            "visits",
            "inside",
            "outside",
            "review",
            "unregistered",
            "unavailable",
        ]
    )
    for day in daylist:
        rows = [r for r in records if r["day"] == day]
        v = Counter(r["status"] for r in visits if r["day"] == day)
        counts = Counter(r["status"] for r in rows)
        writer.writerow(
            [
                day,
                len(rows),
                counts["measured"],
                counts["missing pair"],
                counts["ambiguous"],
                sum("rows" in r.get("components", {}) for r in rows),
                sum("host_valid" in r for r in rows),
                sum("corrected_valid" in r for r in rows),
                sum(v.values()),
                *[
                    v[k]
                    for k in (
                        "INSIDE",
                        "OUTSIDE",
                        "REVIEW",
                        "UNREGISTERED",
                        "UNAVAILABLE",
                    )
                ],
            ]
        )
pairs = load("calibration")["pairs"]
dates = {r["file"]: r["day"] for r in obs}


def performance(p):
    if not p:
        return {}
    return dict(
        n=len(p),
        improved=sum(i["after_pct"] < i["before_pct"] for i in p),
        before=median(i["before_pct"] for i in p),
        after=median(i["after_pct"] for i in p),
    )


result = dict(all_pairs=performance(pairs), omit_star={}, omit_date={})
for star in sorted({p["star"] for p in pairs}):
    result["omit_star"][star] = performance([p for p in pairs if p["star"] != star])
for day in sorted({dates[p[k]] for p in pairs for k in ("first", "second")}):
    result["omit_date"][day] = performance(
        [p for p in pairs if day not in (dates[p["first"]], dates[p["second"]])]
    )
(q / "standard_sensitivity.json").write_text(json.dumps(result, indent=2))
print(result["all_pairs"])
print(
    "Dates",
    len(daylist),
    "science",
    len(set(r["day"] for r in records)),
    "measured",
    len(set(r["day"] for r in records if r["status"] == "measured")),
)
print(Counter(r["status"] for r in records))
print(Counter(r["status"] for r in visits))
print(
    Counter(
        r["coverage"]
        for a in records
        for r in a.get("cr_audit", {}).get("intervals", [])
    )
)
print(
    Counter(
        a.get("components", {}).get("reason", "fit")
        for a in records
        if a["status"] == "measured"
    )
)
print("Tested", sum("corrected_valid" in a for a in records))

# Distinguish exposure-level evidence from per-visit registration.
with (q / "spectra.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "day",
            "file",
            "target",
            "status",
            "placement",
            "spatial_fit",
            "host_bins",
            "corrected_bins",
            "gaps",
            "cr_full",
            "cr_partial",
            "cr_untested",
            "cr_repeat_flags",
            "line_overlaps",
            "wing_limits",
            "joint_z",
        ]
    )
    for row in records:
        cr = row.get("cr_audit", {})
        fit = row.get("components", {})
        gaps = ""
        if row["status"] == "measured":
            path = q / "audit" / row["day"] / Path(row["file"]).stem / "review.json"
            gaps = len(json.loads(path.read_text()).get("gaps", []))
        writer.writerow(
            [
                row["day"],
                row["file"],
                row["target"],
                row["status"],
                row.get("placement")
                or ("matched" if row["status"] == "measured" else ""),
                fit.get("reason", "fit" if fit.get("rows") else ""),
                row.get("host_valid", ""),
                row.get("corrected_valid", ""),
                gaps,
                *[cr.get(k, "") for k in ("full", "partial", "missing")],
                len(cr.get("flags", [])) if cr else "",
                len(cr.get("overlaps", [])) if cr else "",
                len(row["limits"].get("tests", [])) if "limits" in row else "",
                row.get("nebular", {}).get("z", ""),
            ]
        )
with (q / "visits.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "day",
            "target",
            "exposures",
            "status",
            "cross_arcsec",
            "width_arcsec",
            "rms_arcsec",
            "matched_traces",
            "notes",
        ]
    )
    for v in visits:
        writer.writerow(
            [
                v["day"],
                v["target"],
                " ".join(v["science"]),
                v["status"],
                v.get("cross_as", ""),
                v.get("width_as", ""),
                v.get("gaia_radial_rms_as", ""),
                " ".join(
                    n
                    for n, match in v.get("identities", {}).items()
                    if match.get("trace")
                ),
                " | ".join(v["warnings"]),
            ]
        )
