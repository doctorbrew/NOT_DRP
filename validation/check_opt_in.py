"""Check the December positive control and off-slit veto without uploading."""

import argparse
import os
from pathlib import Path
import json
import numpy as np
from astropy.io import fits
from verify import digest

q = Path(os.environ["DRP_OUTPUT"])
day = "2026-12-19"


def products(folder):
    path = q / folder / day / "report.json"
    return json.loads(path.read_text())["validation"]["science_products"]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--fresh",
    action="store_true",
    help="Verify freshly reduced controls instead of the archived reduction",
)
prefix = "fresh-" if parser.parse_args().fresh else ""
default = products(prefix + "nightly")
enabled = products(prefix + "opt-in")
tested = {}
for n in ("ALJl190119.fits", "ALJl190120.fits"):
    if not default[n] == enabled[n] == {"reason": "Outside slit"}:
        raise ValueError(n)
for n in ("ALJl190093.fits", "ALJl190094.fits"):
    if "slit_corrected" in default[n] or not enabled[n]["absolute_requested"]:
        raise ValueError(n)
    tables = []
    for row, key in (
        (default[n], "host_subtracted"),
        (enabled[n], "host_subtracted"),
        (enabled[n], "slit_corrected"),
    ):
        path = Path(row[key]["path"])
        if digest(path) != row[key]["sha256"]:
            raise ValueError(path)
        with fits.open(path, checksum=True) as hd:
            if (
                hd[0].header["SLITCOR"] != (key == "slit_corrected")
                or not hd[0].header["HOSTSUB"]
                or not all(h.verify_checksum() == 1 for h in hd)
            ):
                raise ValueError(path)
            tables.append(hd["SPECTRUM"].data.copy())
    a, b, c = tables
    for name in a.names:
        np.testing.assert_equal(a[name], b[name])
    for name in ("WAVE", "ORIGINAL_OPT"):
        np.testing.assert_equal(a[name], c[name])
    valid = c["VALID"]
    t = c["TRANSMISSION"][valid]
    if (
        valid.sum() < 100
        or not a["VALID"][valid].all()
        or not ((t >= 0.2) & (t <= 1)).all()
    ):
        raise ValueError(n)
    for key in ("FLUX", "ERROR"):
        np.testing.assert_allclose(
            c[key][valid] * t, b[key][valid], rtol=1.0e-10, atol=1.0e-12
        )
        np.testing.assert_equal(np.isfinite(c[key]), valid)
    tested[n] = dict(
        valid=int(valid.sum()),
        host=int(a["VALID"].sum()),
        min_T=float(min(t)),
        max_T=float(max(t)),
    )
print(tested)
(q / (prefix + "slit_test.json")).write_text(json.dumps(tested, indent=2))
