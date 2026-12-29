"""Small local snapshots for ALFOSC acquisition QA. All network access is read-only."""

from datetime import datetime, timezone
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


def cached(path, offline, fetch, decode, *, refresh=False):
    if path.exists() and not refresh:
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
    kwargs.setdefault("timeout", (5, 20))
    response = requests.get(url, **kwargs)
    response.raise_for_status()
    return response


def position(ra, dec):
    ra, dec = float(ra), float(dec)
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError("invalid sky position")
    return ra, dec


FINK_URL = "https://api.ztf.fink-portal.org/api/v1/objects"
ZTF_ID = re.compile(r"ZTF\d{2}[a-z]{7}", re.I)
TNS_ID = re.compile(r"(?:AT|SN)\s*(\d{4}[a-zA-Z]+)", re.I)
REFERENCE_POLICY = "fink-valid-positive-v1+tns-v1+gaia-v3"


def fink_path(cache, target):
    if not ZTF_ID.fullmatch(target):
        raise ValueError("Invalid ZTF identifier")
    return cache / f"{target}_fink.json"


def fetch_fink(target):
    """Fetch valid public ZTF alerts. Do not mix in forced points or upper limits."""
    fields = "objectId candid jd fid magpsf sigmapsf ra dec isdiffpos programid".split()
    response = requests.post(
        FINK_URL,
        json={
            "objectId": target,
            "columns": ",".join("i:" + k for k in fields),
            "output-format": "json",
        },
        timeout=(5, 20),
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise ValueError("Unexpected Fink response")
    data = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("i:objectId") != target:
            raise ValueError("Fink object mismatch")
        if (
            row.get("d:tag", "valid") != "valid"
            or row.get("i:programid") != 1
            or str(row.get("i:isdiffpos")).lower() not in ("t", "1", "true")
            or row.get("i:fid") not in (1, 2, 3)
        ):
            continue
        try:
            ra, dec = position(row["i:ra"], row["i:dec"])
            jd, mag, err = (
                float(row["i:" + key]) for key in ("jd", "magpsf", "sigmapsf")
            )
            candid = str(row["i:candid"])
        except (ValueError, TypeError, KeyError):
            continue
        if not (
            candid.isdigit()
            and int(candid) > 0
            and np.isfinite(jd + mag + err)
            and jd > 2400000.5
            and 0 < mag < 90
            and 0 < err < 1
        ):
            continue
        item = dict(
            obj_id=target,
            candid=candid,
            ra=ra,
            dec=dec,
            mjd=jd - 2400000.5,
            instrument_name="ZTF",
            filter={1: "ztfg", 2: "ztfr", 3: "ztfi"}[row["i:fid"]],
            mag=mag,
            magerr=err,
            magsys="ab",
            origin="Fink",
        )
        if candid in data and data[candid] != item:
            raise ValueError("Conflicting Fink candidate ID")
        data[candid] = item
    return json.dumps(
        dict(
            provider="Fink",
            target=target,
            fetched=datetime.now(timezone.utc).isoformat(),
            data=list(data.values()),
        ),
        allow_nan=False,
    ).encode()


def fink_snapshot(target, cache, offline=True, refresh=False):
    """Read or atomically replace a validated snapshot. Failed queries never erase it."""
    path = fink_path(cache, target)

    def decode(payload):
        snapshot = json.loads(payload)
        if (
            snapshot["target"] != target
            or snapshot["provider"] != "Fink"
            or not snapshot["data"]
        ):
            raise ValueError("Missing or mismatched Fink detections")
        seen = set()
        for row in snapshot["data"]:
            if (
                row["obj_id"] != target
                or row["candid"] in seen
                or row["origin"] != "Fink"
            ):
                raise ValueError("Invalid cached Fink detection")
            position(row["ra"], row["dec"])
            seen.add(row["candid"])
        return snapshot

    return cached(path, offline, lambda: fetch_fink(target), decode, refresh=refresh)


def tns_position(target, cache, offline):
    """Resolve the exact ZTF alias or a named SN/AT. Keep only the object position."""
    named = TNS_ID.fullmatch(target)
    if not named and not ZTF_ID.fullmatch(target):
        raise ValueError("Unsupported TNS lookup")

    def query(endpoint, **params):
        marker = dict(
            tns_id=int(os.environ["TNS_BOT_ID"]),
            type="bot",
            name=os.environ["TNS_BOT_NAME"],
        )
        response = requests.post(
            "https://www.wis-tns.org/api/get/" + endpoint,
            headers={"User-Agent": "tns_marker" + json.dumps(marker)},
            data={"api_key": os.environ["TNS_API_KEY"], "data": json.dumps(params)},
            timeout=(5, 20),
            allow_redirects=False,
        )
        response.raise_for_status()
        data = response.json()["data"]
        return data.get("reply", data) if isinstance(data, dict) else data

    def fetch():
        if named:
            name = named[1]
        else:
            hits = query("search", internal_name=target, internal_name_exact_match=1)
            if not isinstance(hits, list) or len(hits) != 1:
                raise ValueError("No unique TNS match")
            name = hits[0]["objname"]
        obj = query("object", objname=name, photometry="0", spectra="0")
        if obj["objname"] != name or (
            not named
            and target.lower()
            not in re.split(r"[,;\s]+", obj["internal_names"].lower())
        ):
            raise ValueError("TNS ID mismatch")
        return json.dumps(
            dict(
                target=target,
                alias=f"{obj['name_prefix']} {name}",
                ra=obj["radeg"],
                dec=obj["decdeg"],
            )
        ).encode()

    def decode(payload):
        row = json.loads(payload)
        if row["target"] != target or not TNS_ID.fullmatch(row["alias"]):
            raise ValueError("Invalid TNS match")
        return position(row["ra"], row["dec"]), row["alias"]

    return cached(cache / f"{target}_tns.json", offline, fetch, decode)


def cache_filters(cache):
    if __package__:
        from .photometry_qc import filters
    else:
        from photometry_qc import filters
    list(filters(cache / "filters", download=True))


def gaia(ra, dec):
    query = (
        "SELECT source_id,ra,dec,pmra,pmdec,phot_g_mean_mag FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({ra},{dec},0.09))"
    )
    params = dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query)
    try:
        return get("https://gea.esac.esa.int/tap-server/tap/sync", params=params).content
    except requests.RequestException:
        # Same Gaia release, columns and cone. GAVO uses ADQL 2.0 geometry.
        params.update(MAXREC=100000, QUERY=(
            "SELECT source_id,ra,dec,pmra,pmdec,phot_g_mean_mag FROM gaia.dr3lite "
            f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.09))"
        ))
        data = get("https://dc.g-vo.org/tap/sync", params=params, timeout=(6, 50)).content
        table = read_gaia(data)
        from astropy.coordinates import SkyCoord

        separation = SkyCoord(table["ra"], table["dec"], unit="deg").separation(
            SkyCoord(ra, dec, unit="deg")
        )
        if not 0 < len(table) < 100000 or not np.all(separation.deg <= .090001):
            raise ValueError("Invalid Gaia mirror cone")
        return data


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
    ztf = ZTF_ID.fullmatch(target)
    errors = (ValueError, KeyError, TypeError, OSError, requests.RequestException)
    if ztf:
        try:
            snapshot = fink_snapshot(target, cache, offline)
            points = [(r["ra"], r["dec"]) for r in snapshot["data"]]
        except errors as exc:
            warnings.append("Fink cache missing" if offline and not fink_path(cache,target).exists() else f"Fink detections unavailable ({type(exc).__name__})")
        if not offline and points:
            try:
                cache_filters(cache)
            except errors as exc:
                warnings.append(f"Filter cache incomplete ({type(exc).__name__})")
    tns_enabled = all(
        os.environ.get(k) for k in ("TNS_BOT_ID", "TNS_BOT_NAME", "TNS_API_KEY")
    )
    if (ztf or TNS_ID.fullmatch(target)) and (
        tns_enabled or (cache / f"{target}_tns.json").exists()
    ):
        try:
            origin, alias = tns_position(target, cache, offline)
            label = "TNS"
        except errors as exc:
            warnings.append(f"TNS unavailable ({type(exc).__name__})")
    # Reviewed finding chart coordinates in ICRS degrees, keyed by exact target.
    chart = cache / "finding_charts.json"
    if chart.is_file():
        entry = json.loads(chart.read_text()).get(target)
        if entry:
            if not isinstance(entry,dict) or not str(entry.get("source") or "").strip():
                raise ValueError("Missing finding chart provenance")
            manual = position(entry["ra_deg"], entry["dec_deg"])
            if origin is None:
                origin, label = manual, "Finding chart"
            elif np.hypot(((manual[0]-origin[0]+180)%360-180)*np.cos(np.radians(origin[1])),manual[1]-origin[1])*3600 > .3:
                raise ValueError("Finding chart and TNS disagree")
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


def refresh_photometry(targets, cache):
    """Refresh public light curves without changing past acquisition measurements."""
    cache.mkdir(parents=True, exist_ok=True)
    cache_filters(cache)
    for target in sorted(set(targets)):
        if ZTF_ID.fullmatch(target):
            fink_snapshot(target, cache, offline=False, refresh=True)
