"""Audit the published files rather than relying solely on renderer exit status."""

from pathlib import Path
import os, json, hashlib, re
from urllib.parse import unquote, urlsplit
from PIL import Image
from astropy.io import fits
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(page):
    doc = json.loads(page.read_text())
    v = doc["validation"]
    root = Path(doc["root"])
    directory = page.parent
    seen = {}

    def check(p, h):
        p = p.resolve()
        if p not in seen:
            seen[p] = digest(p)
        if seen[p] != h:
            raise ValueError(f"Hash mismatch {p}")

    for path, h in doc["sha256"].items():
        check(directory / unquote(path), h)
    for group in ("host_lines", "trace_review"):
        for review in v.get(group, {}).values():
            if not review.get("evidence"):
                raise ValueError(str(review))
            path = Path(review["evidence"])
            check(path, review["sha256"])
            for name, h in json.loads(
                path.with_name("hashes.json").read_text()
            ).items():
                check(path.parent / name, h)
    for path, record in v.get("telluric", {}).items():
        check(Path(path), record["parent_sha256"])
        folder = root / "telluric" / Path(path).name / record["run"]
        for key, pattern in (
            ("native", "pypeit_raw.fits"),
            ("corrected", "*_tellcorr.fits"),
            ("model", "*_tellmodel.fits"),
        ):
            check(next(folder.glob(pattern)), record["sha256"][key])
    manifest = root / "inputs.json"
    if manifest.exists():
        for name, h in json.loads(manifest.read_text())["files"].items():
            check(root / "raw" / doc["day"] / name, h)
    products = 0
    for name, row in v["science_products"].items():
        if row.get("absolute_requested") or "slit_corrected" in row:
            raise ValueError("Unexpected default slit correction")
        if "host_subtracted_error" in row:
            raise ValueError(str(row))
        if "host_subtracted" not in row:
            continue
        model = row["host_subtracted"]
        path = Path(model["path"])
        check(path, model["sha256"])
        with fits.open(path, checksum=True) as hd:
            data = hd["SPECTRUM"].data
            if (
                not all(h.verify_checksum() == 1 for h in hd)
                or hd[0].header["SLITCOR"]
                or not hd[0].header["HOSTSUB"]
                or v["identity"][name]["trace"] != hd[0].header["TRACEID"]
                or v["identity"][name]["placement"] != "INSIDE"
                or not np.array_equal(
                    data["VALID"], np.isfinite(data["FLUX"] + data["ERROR"])
                )
            ):
                raise ValueError(str(path))
        products += 1
    html = (directory / "index.html").read_text()
    links = set()
    for ref in re.findall(r'(?:src|href)="([^"]+)"', html):
        u = urlsplit(ref)
        if u.scheme or not u.path:
            continue
        link = (directory / unquote(u.path)).resolve()
        if not link.exists():
            raise FileNotFoundError(link)
        links.add(link)
    figures = [p for p in set(seen) | links if p.suffix.lower() == ".jpg"]
    for path in figures:
        with Image.open(path) as im:
            if (
                im.info.get("dpi") != (300, 300)
                or not path.with_suffix(".pdf").exists()
            ):
                raise ValueError(str(path))
            im.verify()
    return dict(
        hashes=len(seen),
        links=len(links),
        pairs=len(figures),
        host_subtracted=products,
        reviewed=len(v["trace_review"]),
        warnings=doc["issues"],
    )


if __name__ == "__main__":
    # Header-only integrity checks of locally generated multi-panel sheets.
    Image.MAX_IMAGE_PIXELS = 500000000
    q = Path(os.environ["DRP_OUTPUT"])
    reports = {}
    for day in json.loads((q / "roots.json").read_text()):
        reports[day] = verify(q / "nightly" / day / "report.json")
        print(
            day, reports[day]["reviewed"], reports[day]["host_subtracted"], flush=True
        )
    (q / "verification.json").write_text(json.dumps(reports, indent=2))
