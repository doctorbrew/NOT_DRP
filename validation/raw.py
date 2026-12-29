"""Fresh checked reductions of staged, hash-verified reference datasets."""

import sys, subprocess, json, shutil, hashlib, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

here = Path(__file__).resolve().parent
plan = json.loads((here / "controls.json").read_text())


def run(day):
    src = Path(sys.argv[1]).resolve() / day
    dst = Path(sys.argv[2]).resolve() / day
    dst.mkdir(parents=True, exist_ok=False)
    results = {}

    def call(stage, *args):
        with (dst / (stage + ".log")).open("w") as stream:
            results[stage] = subprocess.call(
                [sys.executable, here / "invoke.py", *args],
                cwd=dst,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        print(day, stage, results[stage], flush=True)
        if results[stage]:
            raise RuntimeError(stage)

    try:
        if shutil.disk_usage(dst).free < 3e9:
            raise OSError("Insufficient free space")
        for d in ["datasets", "calibs", "sci", "sens", "QA"]:
            (dst / d).mkdir()
        for d in ["raw", "etc"]:
            (dst / d).symlink_to(src / d)
        if (src / "QA" / "acquisition").is_dir():
            (dst / "QA" / "acquisition").symlink_to(src / "QA" / "acquisition")
        for f, sha in json.loads((src / "inputs.json").read_text())["files"].items():
            if hashlib.sha256((dst / "raw" / day / f).read_bytes()).hexdigest() != sha:
                raise ValueError(f)
        target, standard = plan[day]
        for stage, name in [("science", target), ("standard", "STD-" + standard)]:
            config = Path("datasets") / (day + "-" + name + ".pypeit")
            shutil.copyfile(src / config, dst / config)
            x = "244" if day == "2025-03-23" and stage == "science" else "249"
            call(stage, "reduce_checked", config, "--spat", x, "--no-acquisition")
        call("response", "create_sensfunc", day, "--standard", standard)
        spectra = sorted((dst / "sci" / (day + "-" + target)).glob("spec1d*.fits"))
        call(
            "flux",
            "apply_fluxcal",
            "--sensfile",
            next((dst / "sens").glob("*.fits")),
            *spectra
        )
        traces = json.loads((src / "traces.json").read_text())["current"]
        call(
            "coadd",
            "combine_spectra",
            "--no-telluric",
            "-o",
            target + "_combine.fits",
            *[s for t in traces for s in ["--trace", t]],
            *spectra
        )
        call(
            "export",
            "convert_spec1d",
            target + "_combine.fits",
            "datasets/" + day + "-" + target + ".pypeit",
            "--no-plot",
        )
    except Exception:
        results["failure"] = traceback.format_exc()
    finally:
        (dst / "results.json").write_text(json.dumps(results, indent=2))
    return results.get("export") != 0


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        sys.exit(int(any(list(pool.map(run, sys.argv[3:] or sorted(plan))))))
