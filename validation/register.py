import os
from scripts.acquisition import visits, analyze
from scripts.acquisition_catalogs import gaia, position, read_gaia
from pathlib import Path
from scripts import acquisition_catalogs, identity, slit_losses
from astropy.io import fits

fetch = acquisition_catalogs.get


def bounded(url, **kwargs):
    kwargs["timeout"] = (4, 9)
    return fetch(url, **kwargs)


acquisition_catalogs.get = bounded
import tempfile, json, shutil
from concurrent.futures import ThreadPoolExecutor

Q = Path(os.environ["DRP_OUTPUT"])
records = json.loads((Q / "exposures.json").read_text())
inputs = {r["file"]: r for r in records if r["role"] == "Science"}


def register(path):
    raw = Path(path)
    day = raw.name
    out = []
    cache = Q / "catalogues" / day
    cache.mkdir(exist_ok=True, parents=True)
    for src in [
        *Path(os.environ["DRP_CONTROLS"]).glob("*/" + day + "/QA/acquisition/*/cache"),
        *Path("QA/reductions").glob(day + "/trace*/QA/acquisition/*/cache"),
    ]:
        for p in src.iterdir():
            if p.is_file() and not (cache / p.name).exists():
                shutil.copyfile(p, cache / p.name)
    for pair, hh, why in visits(raw):
        frames = [
            h["FILENAME"]
            for h in hh
            if h["FILENAME"] in inputs
            and Path(inputs[h["FILENAME"]]["raw"]).parent == raw
        ]
        if not frames:
            continue
        h = hh[0]
        stats = dict(
            stem="check",
            target=h["OBJECT"],
            science=frames,
            day=day,
            status="UNAVAILABLE",
        )
        warnings = []
        if not pair:
            warnings.append(why)
        else:
            try:
                target = h["OBJECT"]
                if (
                    acquisition_catalogs.ZTF_ID.fullmatch(target)
                    and os.getenv("DRP_FETCH") == "1"
                ):
                    try:
                        acquisition_catalogs.fink_snapshot(target, cache, False)
                    except Exception as exc:
                        warnings.append("Fink retrieval failed " + type(exc).__name__)
                if not (cache / (h["OBJECT"] + "_tns.json")).exists():
                    loc = position(15 * float(h["OBJRA"]), h["OBJDEC"])
                    data = cache / ("%.8f_%.8f_gaia.csv" % loc)
                    if not data.exists():
                        saved = next((Q / "catalogues").glob("*/" + data.name), None)
                        if saved:
                            shutil.copyfile(saved, data)
                    if not data.exists() and os.getenv("DRP_FETCH") == "1":
                        try:
                            b = gaia(*loc)
                            read_gaia(b)
                            data.write_bytes(b)
                        except Exception as exc:
                            warnings.append(type(exc).__name__)
                with tempfile.TemporaryDirectory() as d:
                    analyze(raw, pair, h, cache, True, Path(d), stats, warnings)
                    visit = dict(stats, files=list(Path(d).glob("*.fits")))
                    stats["identities"] = {}
                    for n in frames:
                        spec = inputs[n]["spec"]
                        if not spec:
                            continue
                        with fits.open(spec) as hd:
                            traces = {
                                o.name: dict(
                                    pos=o.header.get("SPAT_PIXPOS"),
                                    used=o.name == inputs[n]["trace"],
                                )
                                for o in hd
                                if o.name.startswith("SPAT")
                            }
                        f = dict(raw=raw / n, visit=visit, traces=traces)
                        info = stats["identities"][n] = identity.identify(f)
                        if stats["status"] in ["INSIDE", "OUTSIDE"]:
                            try:
                                model = slit_losses.estimate(
                                    f, slit_losses.acquisition_psf(visit, cache, raw)
                                )
                                info["model"] = model[0]
                            except (ValueError, KeyError, OSError) as exc:
                                info["model_error"] = str(exc)
            except Exception as exc:
                warnings.append(str(exc))
        stats["warnings"] = warnings
        out.append(stats)
        print(day, frames[0], stats["status"], warnings[:1], flush=True)
    return out


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        result = [
            r
            for group in pool.map(
                register,
                sorted(set(str(Path(r["raw"]).parent) for r in inputs.values())),
            )
            for r in group
        ]
    (Q / "registration.json").write_text(
        json.dumps(result, default=lambda v: v.item(), indent=2)
    )
