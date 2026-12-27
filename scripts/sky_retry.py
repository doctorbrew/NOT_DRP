"""One conservative Grism 4 retry for centred, positive-continuum targets."""

import json
from pathlib import Path
import re

import numpy as np
from astropy.io import fits


def regions(folder, spat, radius, missing):
    """Use the intersection of blank bands across the failed sequence."""
    capture = folder / "reduction-evidence"
    record = json.loads((capture / "capture.json").read_text())
    if record["status"] != "complete" or record["errors"] or not record["products"]:
        raise ValueError("Incomplete reduction evidence")
    # Restrict the preset to centred, unbinned 500-column ALFOSC windows.
    if abs(spat - 250) + radius > 20:
        raise ValueError("Review sky manually for off-centre extraction")
    raws = set()
    for name in record["products"]:
        with fits.open(folder / name) as image:
            header = image[0].header
            if (
                header["BINNING"] != "1,1"
                or header["PYP_SPEC"] != "not_alfosc"
                or header["DISPNAME"] != "Grism_4"
                or image["DET01-SCIIMG"].header["NAXIS1"] != 500
                or len(image["DET01-SLITS"].data["spat_id"]) != 1
            ):
                raise ValueError("Unexpected spatial window")
            raws.add(header["FILENAME"])
    if len(raws) != len(record["products"]) or not set(missing) <= raws:
        raise ValueError("Missing or duplicated sky retry inputs")
    if missing:
        # A missing 1D product alone is not evidence for a failed sky fit.
        last = {p["raw"]: p["file"] for p in record["passes"]}
        for raw in missing:
            with np.load(capture / last[raw], allow_pickle=False) as data:
                if not 0 < np.mean(data["sky_input"]) < 0.2:
                    raise ValueError("Missing extraction without severe sky masking")
        # With no reliable trace map, leave the central 40% out altogether.
        lo, hi = 30, 70
    else:
        lo, hi = 42, 58
    left, right = 8, 92
    for path in folder.glob("spec1d*.fits"):
        with fits.open(path) as hdus:
            for obj in hdus[1:]:
                if not obj.name.startswith("SPAT"):
                    continue
                # Exclude contaminating traces plus a 5% buffer on either side.
                x = float(obj.header["SPAT_PIXPOS"]) / 5
                if x < lo + 5:
                    left = max(left, int(np.ceil(x + 5)))
                elif x > hi - 5:
                    right = min(right, int(np.floor(x - 5)))
    if min(lo - left, right - hi) < 15:
        raise ValueError("Too little uncontaminated sky on both sides")
    return f"{left}:{lo},{hi}:{right}"


def retry(dataset, spat, radius, error, run, check):
    """Keep the original products and restore them on any retry failure."""
    text = dataset.read_text()
    folder = Path(re.search(r"(?m)^scidir[ \t]*=[ \t]*(.+)$", text)[1].strip())
    bands = regions(folder, spat, radius, error.missing)
    first = folder.with_name("." + folder.name + "-first")
    failed = folder.with_name("." + folder.name + "-failed-retry")
    trial = dataset.with_suffix(".retry.pypeit")
    if (
        first.exists()
        or failed.exists()
        or folder.is_symlink()
        or any(
            p.name != "reduction-evidence"
            and not p.name.startswith(("spec1d_", "spec2d_"))
            for p in folder.iterdir()
        )
    ):
        raise ValueError("Sky retry requires a dedicated fresh science directory")
    with trial.open("x") as out:
        out.write(re.sub(r"(?m)^(qadir[ \t]*=[ \t]*\S+)$", r"\1-retry", text))
    folder.rename(first)
    try:
        run(trial, bands, 0.6, 2.5)
        result = check(trial, spat, radius)
        note = dict(
            reason=str(error),
            regions=bands,
            spacing=0.6,
            boxcar_arcsec=2.5,
            initial=first.name,
            review_required=True,
        )
        (folder / "reduction-evidence" / "sky-retry.json").write_text(
            json.dumps(note, indent=2)
        )
        return result
    except BaseException:
        if folder.exists():
            folder.rename(failed)
        first.rename(folder)
        raise
