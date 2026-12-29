import os
from pathlib import Path
import json, tempfile, traceback
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict, Counter
from scripts.trace_review import analysis, contamination
from scripts.host_lines import alfosc
from scripts import nightly_wavelength as wave, host_extract
from scripts.trace_review.products import extract

Q = Path(os.environ["DRP_OUTPUT"])

from legacy import compatible

identities = {
    n: i
    for r in json.loads((Q / "registration.json").read_text())
    for n, i in r.get("identities", {}).items()
}
placements = {
    n: r["status"]
    for r in json.loads((Q / "registration.json").read_text())
    for n in r["science"]
}


def dump(p, data):
    p.write_text(
        json.dumps(data, allow_nan=False, indent=2, default=lambda v: v.item())
    )


def run(group):
    items = []
    status = []
    pending = []
    for r in group:
        n = r["file"]
        t = r["trace"]
        row = dict(file=n, day=r["day"], target=r["target"])
        status.append(row)
        if not r["spec"] or not r["image"]:
            row.update(status="missing pair")
            continue
        match = identities.get(n, {})
        if not t and match.get("trace"):
            t = match["trace"]
            row["recovered_trace"] = t
        if not t:
            row.update(status="ambiguous")
            continue
        try:
            folder = Q / "audit" / r["day"] / n[:-5]
            folder.mkdir(parents=True, exist_ok=True)
            f = {k: Path(r[k]) for k in ("raw", "image", "spec")}
            inp = {k: analysis.digest(p) for k, p in f.items()}
            with compatible(f, {}) as ff:
                host, _ = alfosc.measure(ff["spec"], ff["image"], t)
            status_now = placements.get(n, "Unverified")
            host["placement"] = (
                ""
                if status_now == "INSIDE" and match.get("trace") == t
                else ("Trace unverified" if status_now == "INSIDE" else status_now)
            )
            model = match.get("model")
            if model and model["trace"] == t:
                fw = (
                    model["seeing_as"]
                    / host["scale_as"]
                    * (model["airmass_mid"] / model["acquisition_airmass"]) ** 0.6
                    * (6000 / model["reference_A"]) ** -0.2
                )
                try:
                    with compatible(f, {}) as ff, host_extract.extract(
                        ff["spec"], ff["image"], t, fw, beta=model["beta"]
                    ) as trial:
                        trial.writeto(
                            folder / "Point.fits", checksum=True, overwrite=True
                        )
                    host["point"] = dict(fwhm_px=fw, beta=model["beta"])
                except (ValueError, KeyError, OSError) as exc:
                    row["psf_error"] = str(exc)
            pending.append((r, f, host, folder, inp, row))
        except Exception as exc:
            row.update(status="error", reason=str(exc))
            traceback.print_exc()
    for r, f, host, folder, inp, row in pending:
        try:
            peers = [
                (1 + h["spectral"]["z"])
                * h["velocity_factor"]
                / host["velocity_factor"]
                - 1
                for _, _, h, _, _, _ in pending
                if h is not host
                and not h["placement"]
                and h["spectral"]["z"] is not None
            ]
            if peers and np.ptp(peers) < 0.0015 and not host["placement"]:
                inp.update(peer_z=float(np.median(peers)))
            with compatible(f, {}) as ff, tempfile.TemporaryDirectory() as tmp:
                ff["lines"] = dict(record=host, folder=folder)
                try:
                    arc = wave.arc_path(Path(r["root"]), f["image"])
                except (ValueError, KeyError):
                    arc = Path("missing")
                rec, s = analysis.measure(ff, Path(tmp), inp, arc)
                if (
                    not rec["placement"]
                    and rec["components"].get("rows")
                    and rec.get("seeing_px")
                    and rec["contrast"]["accepted"]
                ):
                    try:
                        native = extract(rec, s, ff["spec"])
                        corrected = extract(
                            rec, s, ff["spec"], identities[r["file"]]["model"]
                        )
                        ok = corrected["VALID"]
                        for key in ["FLUX", "ERROR"]:
                            np.testing.assert_allclose(
                                corrected[key][ok] * corrected["TRANSMISSION"][ok],
                                native[key][ok],
                            )
                        row.update(
                            host_valid=int(native["VALID"].sum()),
                            corrected_valid=int(ok.sum()),
                        )
                    except (ValueError, KeyError) as exc:
                        row["correction_error"] = str(exc)
                keys = (
                    "w",
                    "r6_counts",
                    "r6_sigma",
                    "r10_counts",
                    "r10_sigma",
                    "peer_data",
                    "peer_err",
                )
                keep = {
                    k: v
                    for k, v in s.items()
                    if k.startswith(("component_", "inner_", "point_"))
                    or k in keys
                    or k.endswith(
                        (
                            "_offset",
                            "_post_blend_profile",
                            "_post_blend_profile_variance",
                        )
                    )
                }
                np.savez_compressed(folder / "maps.npz", **keep)
                dump(folder / "review.json", rec)
                items.append((rec, {k: keep[k] for k in keys}))
                row.update(
                    status="measured",
                    components=rec["components"],
                    cr=len(rec["cr_runs"]),
                    limits=rec["limits"],
                    seed=rec["seed"],
                    basis=rec["basis"],
                    placement=host["placement"],
                    emission=rec.get("emission", {}).get("summary"),
                )
        except Exception as exc:
            row.update(status="error", reason=str(exc))
            traceback.print_exc()
    review = contamination.visit(items)
    for row in status:
        row.update(review.get(row["file"], {}))
    print(
        group[0]["day"], group[0]["target"], [r["status"] for r in status], flush=True
    )
    dump(Q / "audit" / (group[0]["file"] + ".json"), status)
    return status


if __name__ == "__main__":
    (Q / "audit").mkdir(exist_ok=True)
    groups = defaultdict(list)
    for r in json.loads((Q / "exposures.json").read_text()):
        if r["role"] == "Science":
            groups[r["day"], r["target"], r["visit"] or r["file"]].append(r)
    with ProcessPoolExecutor(3) as pool:
        results = [r for rows in pool.map(run, groups.values()) for r in rows]
    dump(Q / "science.json", results)
    print(Counter(r["status"] for r in results))
    if any(r["status"] == "error" for r in results):
        raise SystemExit(1)
