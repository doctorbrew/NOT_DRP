"""Rebuild dated pages using a JSON map of dates to reduction roots."""

import os, subprocess, sys, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

q = Path(os.environ["DRP_OUTPUT"]).resolve()
roots = json.loads((q / "roots.json").read_text())


def rebuild(day):
    root = Path(roots[day])
    run = max((q / "acquisition" / day).glob("run-*"), default=None)
    with (q / (day + "-refresh.log")).open("w") as stream:
        result = subprocess.run(
            [
                sys.executable,
                "scripts/nightly_log.py",
                day,
                "--root",
                root,
                "--output",
                q / "nightly",
                *(["--acquisition-run", run] if run else []),
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        print(day, result.returncode, flush=True)
        return result.returncode


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        sys.exit(int(any(list(pool.map(rebuild, sys.argv[1:] or roots)))))
