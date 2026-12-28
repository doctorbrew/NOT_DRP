"""Offline cross-checks of ALFOSC responses and repeated standard stars."""

from pathlib import Path
import hashlib
import re
from itertools import combinations

import numpy as np
from astropy.io import fits
from astropy.time import Time

if __package__:
    from .slit_losses import observing_geometry, slit_losses
else:
    from slit_losses import observing_geometry, slit_losses


def record_response(frame, response):
    with fits.open(frame, mode="update") as hd:
        h = hd[0].header
        date = fits.getheader(response)["DATE-OBS"]
        h["DRPSENS"] = Path(response).name
        h["DRPSHA"] = hashlib.sha256(Path(response).read_bytes()).hexdigest()
        h["DRPDATE"] = date
        h["DRPAGE"] = abs(h["MJD"] - Time(date).mjd) * 24


def provenance(frame, root):
    h = fits.getheader(frame)
    name = h.get("DRPSENS")
    if not name:
        history = "".join(h.get("HISTORY", []))
        names = re.findall(r'Flux calibration "([^"]+)"', history)
        if not names:
            return None
        name = Path(names[-1]).name
    path = root / "sens" / Path(name).name
    if not path.is_file():
        return dict(response=name, warning="Response file unavailable")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if h.get("DRPSHA", digest) != digest:
        return dict(response=name, warning="Response digest changed")
    date = fits.getheader(path)["DATE-OBS"]
    age = 24 * abs(h["MJD"] - Time(date).mjd)
    return dict(
        response=name,
        age_hours=age,
        date=date,
        sha256=digest,
        verified="DRPSHA" in h,
        warning="Response more than 12 h away" if age > 12 else "",
    )


def compare_response(old, new, old_trace, new_trace):
    """Match the same exposure and trace. Report calibration separately from extraction."""
    with fits.open(old) as a, fits.open(new) as b:
        for key in (
            "FILENAME",
            "DATE-OBS",
            "PYP_SPEC",
            "DISPNAME",
            "DECKER",
            "TARGET",
            "EXPTIME",
        ):
            if a[0].header[key] != b[0].header[key]:
                raise ValueError("Different exposures")
        if (
            abs(a[old_trace].header["SPAT_PIXPOS"] - b[new_trace].header["SPAT_PIXPOS"])
            > 3
        ):
            raise ValueError("Trace positions disagree")
        spectra = []
        for h, t in [(a, old_trace), (b, new_trace)]:
            d = h[t].data
            w, c, f, iv, m = [
                d["OPT_" + s].ravel()
                for s in ("WAVE", "COUNTS", "FLAM", "FLAM_IVAR", "MASK")
            ]
            use = (
                m.astype(bool)
                & np.isfinite(w + c + f + iv)
                & (c > 0)
                & (iv > 0)
                & (f * np.sqrt(iv) >= 3)
            )
            spectra.append((w[use], c[use], f[use]))
        w, c, f = spectra[0]
        u, k, g = spectra[1]
        if (
            min(len(w), len(u)) < 100
            or np.any(np.diff(u) <= 0)
            or np.any(np.diff(w) <= 0)
        ):
            raise ValueError("Insufficient sampling")
        j = np.searchsorted(u, w).clip(1, len(u) - 1)
        j -= abs(w - u[j - 1]) < abs(w - u[j])
        good = (abs(w - u[j]) < 1.8) & (np.bincount(j, minlength=len(u))[j] == 1)
        out = {}
        for lo, hi in [(4000, 9000), (4000, 5500), (5500, 7000), (7000, 9000)]:
            m = good & (w >= lo) & (w < hi)
            if m.sum() < 50:
                continue
            counts = k[j[m]] / c[m]
            flux = g[j[m]] / f[m]
            out[str(lo) + "-" + str(hi)] = dict(
                n=int(m.sum()),
                **{
                    key: float(100 * (np.median(val) - 1))
                    for key, val in (
                        ("counts_pct", counts),
                        ("flux_pct", flux),
                        ("response_pct", flux / counts),
                    )
                }
            )
        return out


BANDS = (
    (4200, 4300),
    (4450, 4550),
    (5100, 5200),
    (5400, 5500),
    (6000, 6100),
    (6450, 6500),
    (7050, 7150),
    (8000, 8100),
)


def standard(raw, spec, trace):
    """Use a trace seeing proxy and zero centring offset, without self-calibration."""
    from pypeit import dataPaths

    h = fits.getheader(raw)
    x, q = observing_geometry(h)
    with fits.open(spec) as hd:
        head = hd[0].header
        if (
            head["FILENAME"] != h["FILENAME"]
            or head["DATE-OBS"] != h["DATE-OBS"]
            or head["DISPNAME"] != "Grism_4"
            or head["BINNING"] != "1,1"
            or head["DECKER"] != h["ALAPRTNM"]
            or h["IMAGETYP"] != "STD"
        ):
            raise ValueError("Standard or setup mismatch")
        t = hd[trace]
        d = t.data
        fw = t.header["FWHM"]
        if not 2 <= fw <= 15:
            raise ValueError("Unusable seeing proxy")
        w, c, m, iv = [
            d["OPT_" + k].ravel() for k in ("WAVE", "COUNTS", "MASK", "COUNTS_IVAR")
        ]
        good = m.astype(bool) & np.isfinite(w + c + iv) & (iv > 0) & (c > 0)
        if not np.all(np.diff(w[good]) > 0):
            raise ValueError("Invalid dispersion")
        extinction = np.loadtxt(
            dataPaths.extinction.get_file_path("lapalmaextinct.dat")
        )
        dw = np.gradient(w)
        use = good & (dw > 2.5) & (dw < 5)
        signal = (
            c[use]
            / (h["EXPTIME"] * dw[use])
            * 10 ** (0.4 * x.mean() * np.interp(w[use], *extinction.T))
        )
        widths = float(h["ALAPRTNM"].split("_")[1])
        bins = []
        waves = []
        for lo, hi in BANDS:
            band = signal[(w[use] >= lo) & (w[use] < hi)]
            if len(band) < 10 or np.median(band) <= 0:
                raise ValueError("Missing standard continuum")
            bins.append(np.median(band))
            waves.append((lo + hi) / 2)
        transmission = slit_losses(
            waves,
            width_as=widths,
            seeing_as=fw * 0.2138,
            beta=3.4,
            airmass=x[:, None],
            slit_pa_deg=h["FIELD"],
            parallactic_deg=q[:, None],
        )["transmission"].mean(0)
        if not np.isfinite(transmission).all() or transmission.min() < 0.1:
            raise ValueError("Very low predicted throughput")
        return dict(
            star=h["OBJECT"].strip(),
            trace=trace,
            file=h["FILENAME"],
            airmass=float(x.mean()),
            width=widths,
            seeing_proxy=fw * 0.2138,
            wave=waves,
            rate=np.array(bins).tolist(),
            transmission=transmission.tolist(),
        )


def repeat_standards(records):
    for a, b in combinations(records, 2):
        if a["star"] != b["star"] or a["file"] == b["file"]:
            continue
        ratios = np.array(a["rate"]) / np.array(b["rate"])
        change = np.array(b["transmission"]) / np.array(a["transmission"])

        def mismatch(r):
            return float(100 * np.median(abs(r / np.median(r) - 1)))

        yield dict(
            star=a["star"],
            first=a["file"],
            second=b["file"],
            before_pct=mismatch(ratios),
            after_pct=mismatch(ratios * change),
        )


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--standard",
        nargs=3,
        action="append",
        default=[],
        metavar=("RAW", "SPEC1D", "TRACE"),
        help="Repeat for each unbinned Grism 4 standard.",
    )
    parser.add_argument(
        "--compare",
        nargs=4,
        action="append",
        default=[],
        metavar=("OLD", "NEW", "OLD_TRACE", "NEW_TRACE"),
        help="Compare two reductions of the same exposure.",
    )
    args = parser.parse_args()
    if not args.standard and not args.compare:
        parser.error("Supply --standard or --compare")
    standards, comparisons, withheld = [], [], []
    for files in args.standard:
        try:
            standards.append(standard(*files))
        except (ValueError, KeyError, OSError) as exc:
            withheld.append(dict(inputs=files, reason=str(exc)))
    for files in args.compare:
        try:
            bands = compare_response(*files)
            if not bands:
                raise ValueError("Insufficient matched samples")
            comparisons.append(dict(inputs=files, bands=bands))
        except (ValueError, KeyError, OSError) as exc:
            withheld.append(dict(inputs=files, reason=str(exc)))
    print(
        json.dumps(
            dict(
                standards=standards,
                pairs=list(repeat_standards(standards)),
                comparisons=comparisons,
                withheld=withheld,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
