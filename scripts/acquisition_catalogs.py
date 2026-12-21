"""Small local snapshots for ALFOSC acquisition QA. All network access is read-only."""

import io
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS


def cached(path, offline, fetch, decode):
    if path.exists():
        return decode(path.read_bytes())
    if offline:
        raise ValueError("not cached")
    data = fetch()
    value = decode(data)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)
    return value


def get(url, **kwargs):
    response = requests.get(url, timeout=(5, 20), **kwargs)
    response.raise_for_status()
    return response


def position(ra, dec):
    ra, dec = float(ra), float(dec)
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError("invalid sky position")
    return ra, dec


def fritz(target, cache, offline, warnings):
    token = os.environ.get("FRITZ_TOKEN")
    url = "https://fritz.science/api/sources/" + target

    def request(suffix=""):
        if not token:
            raise ValueError("FRITZ_TOKEN unavailable")
        return get(url + suffix, headers={"Authorization": "token " + token}).json()[
            "data"
        ]

    def source():
        obj = request()
        if obj["id"].lower() != target.lower():
            raise ValueError("Fritz ID mismatch")
        return json.dumps(
            [*position(obj["ra"], obj["dec"]), obj.get("tns_name") or ""]
        ).encode()

    def photometry():
        points = []
        rows = request("/photometry?format=mag&magsys=ab")
        try:
            cache_measurements(target, cache, rows)
            if not any(r.get("obj_id") == target for r in rows):
                raise ValueError("No matching photometry")
            if __package__:
                from .photometry_qc import filters
            else:
                from photometry_qc import filters
            list(filters(cache / "filters", download=True))
        except Exception as exc:
            warnings.append(f"Photometry cache incomplete ({type(exc).__name__})")
        for p in rows:
            if (
                str(p.get("filter")).startswith("ztf")
                and p.get("mag") is not None
                and p.get("ra") is not None
                and p.get("dec") is not None
            ):
                points.append(position(p["ra"], p["dec"]))
        return json.dumps(points).encode()

    ra, dec, alias = cached(cache / f"{target}.json", offline, source, json.loads)
    try:
        pts = cached(cache / f"{target}_ztf.json", offline, photometry, json.loads)
    except (ValueError, KeyError, TypeError, requests.RequestException) as exc:
        warnings.append(f"ZTF photometry unavailable ({type(exc).__name__})")
        pts = []
    return position(ra, dec), alias, pts


def gaia(ra, dec):
    query = (
        "SELECT source_id,ra,dec,pmra,pmdec,phot_g_mean_mag FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({ra},{dec},0.09))"
    )
    return get(
        "https://gea.esac.esa.int/tap-server/tap/sync",
        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query},
    ).content


def read_gaia(data):
    table = Table.read(io.BytesIO(data), format="ascii.csv")
    table = table["source_id", "ra", "dec", "pmra", "pmdec", "phot_g_mean_mag"]
    table.sort("phot_g_mean_mag")
    return table


def legacy(ra, dec):
    return get(
        "https://www.legacysurvey.org/viewer/fits-cutout",
        params={
            "ra": ra,
            "dec": dec,
            "layer": "ls-dr10",
            "pixscale": 0.262,
            "size": 240,
            "bands": "r",
        },
    ).content


def read_legacy(data):
    image, h = fits.getdata(io.BytesIO(data), header=True)
    if (
        h.get("VERSION") != "DR10"
        or h.get("BANDS") != "r"
        or image.ndim != 2
        or not np.nanstd(image) > 0
    ):
        raise ValueError("no Legacy Surveys DR10 r coverage")
    return image, WCS(h).celestial


def references(header, cache, offline, warnings):
    """Use the TCS catalogue, never the offset telescope pointing, as fallback."""
    target = header["OBJECT"]
    points, alias, label = [], "", "TCS"
    origin = None
    if re.fullmatch(r"ZTF\d{2}[a-z]{7}", target, re.I):
        try:
            origin, alias, points = fritz(target, cache, offline, warnings)
            label = "Fritz"
        except (ValueError, KeyError, TypeError, requests.RequestException) as exc:
            warnings.append(f"Fritz unavailable ({type(exc).__name__}), using TCS")
    if origin is None:
        origin = position(15 * float(header["OBJRA"]), header["OBJDEC"])
    key = "%.8f_%.8f" % origin
    try:
        stars = cached(
            cache / (key + "_gaia.csv"), offline, lambda: gaia(*origin), read_gaia
        )
    except Exception as exc:
        warnings.append(f"Gaia unavailable ({type(exc).__name__})")
        stars = None
    template = None
    if stars is not None:
        try:
            template = cached(
                cache / (key + "_dr10.fits"),
                offline,
                lambda: legacy(*origin),
                read_legacy,
            )
        except Exception as exc:
            warnings.append(f"DR10 unavailable ({type(exc).__name__})")
    return (
        origin,
        alias,
        label,
        np.asarray(points, float).reshape(-1, 2),
        stars,
        template,
    )


def cache_measurements(target, cache, rows):
    """Keep only the ZTF AB fields needed for offline spectral checks."""
    from datetime import datetime, timezone

    if not re.fullmatch(r"ZTF\d{2}[a-z]{7}", target, re.I):
        raise ValueError("Invalid ZTF identifier")
    keys = "obj_id instrument_name filter mjd mag magerr magsys origin".split()
    data = [
        {key: r.get(key) for key in keys}
        for r in rows
        if r.get("obj_id") == target
        and r.get("instrument_name") == "ZTF"
        and r.get("filter") in ("ztfg", "ztfr")
        and str(r.get("magsys")).lower() == "ab"
        and r.get("mag") is not None
        and r.get("magerr") is not None
    ]
    snapshot = dict(fetched=datetime.now(timezone.utc).isoformat(), data=data)
    with NamedTemporaryFile(mode="w", dir=cache, delete=False) as tmp:
        json.dump(snapshot, tmp, allow_nan=False)
    Path(tmp.name).replace(cache / f"{target}_photometry.json")


def refresh_photometry(targets, cache):
    """Explicit read-only refresh for older nights and late-arriving photometry."""
    if __package__:
        from .photometry_qc import filters
    else:
        from photometry_qc import filters
    cache.mkdir(parents=True, exist_ok=True)
    list(filters(cache / "filters", download=True))
    token = os.environ.get("FRITZ_TOKEN")
    if not token:
        raise ValueError("FRITZ_TOKEN unavailable")
    for target in sorted(set(targets)):
        if not re.fullmatch(r"ZTF\d{2}[a-z]{7}", target, re.I):
            continue
        rows = get(
            f"https://fritz.science/api/sources/{target}/photometry",
            params={"format": "mag", "magsys": "ab"},
            headers={"Authorization": "token " + token},
        ).json()["data"]
        cache_measurements(target, cache, rows)
