"""Shared Fritz upload helpers. Credentials are only read during requests."""
import os
from pathlib import Path
from urllib.parse import quote
import re
import requests
from astropy.io import ascii


def api(method, endpoint, data=None):
    """Call Fritz without logging credentials; stop on HTTP failures."""
    response = requests.request(
        method, endpoint, json=data,
        headers={"Authorization": "token " + os.environ["FRITZ_TOKEN"]}, timeout=30,
    )
    print(f"HTTP code: {response.status_code}, {response.reason}")
    response.raise_for_status()
    return response


def get_groups(source):
    """Return source groups, stopping rather than uploading after a failed lookup."""
    source = quote(str(source), safe="")
    payload = api("GET", f"https://fritz.science/api/sources/{source}").json()
    if payload.get("status") == "error" or not isinstance(payload.get("data"), dict):
        raise ValueError("Fritz returned an unsuccessful source lookup.")
    groups = payload["data"].get("groups")
    if not isinstance(groups, list) or any(not isinstance(g, dict) or "id" not in g for g in groups):
        raise ValueError("Fritz returned an unexpected source-group format.")
    return groups


def my_groups():
    """Inspect accessible groups without adding them to the upload audience."""
    payload = api("GET", "https://fritz.science/api/groups").json()
    data = payload.get("data")
    if payload.get("status") == "error":
        raise ValueError("Fritz group lookup failed.")
    if isinstance(data, list):
        return {"groups": data}
    if isinstance(data, dict) and any(
        key in data for key in ("user_groups", "user_accessible_groups", "all_groups", "groups")
    ):
        return data
    raise ValueError("Fritz returned an unexpected group-list format.")


def read_upload_spectrum(filename):
    """Read the selected ASCII file and its metadata from the same snapshot."""
    if "OFFSLIT" in Path(filename).stem.upper():
        raise ValueError("Off-slit diagnostic. Upload blocked.")
    contents = Path(filename).read_text()
    spectrum = ascii.read(contents.splitlines(), format="no_header", guess=False, names=("WAVE", "FLUX", "FLUX_ERR"))
    metadata = {}
    for comment in spectrum.meta.get("comments", []):
        match = re.match(r"^\s*([^:=]+?)\s*[:=]\s*(.*?)\s*$", comment)
        if match:
            metadata[match.group(1).strip().upper()] = match.group(2).strip()
    for key in ("OBJECT", "DATE-OBS"):
        if not metadata.get(key):
            raise ValueError(f"Selected spectrum is missing {key} metadata: {filename}")
    if metadata.get("PLACEMENT") in ("OUTSIDE", "MIXED") or metadata.get("UPLOAD") == "BLOCKED":
        raise ValueError("Off-slit or mixed spectrum. Upload blocked.")
    return spectrum, metadata, contents


def recipients(present, extra=()):
    """Keep the current groups unless a user explicitly adds more."""
    ids = sorted({int(group) for group in [*present, *extra]})
    if not ids or min(ids) <= 0:
        raise ValueError("Check Fritz sharing groups before submission")
    return ids


def verify_destination(metadata, source, contents):
    """Require a source-specific acknowledgement for legacy, ambiguous or alias uploads."""
    import hashlib
    if (metadata.get('UPLOAD') == 'BLOCKED' or metadata.get('PLACEMENT') in ('OUTSIDE','MIXED')
            or metadata.get('OBJECT') == 'UNIDENTIFIED' or metadata.get('QAONLY','').lower() in ('true','1','t')):
        raise ValueError('Diagnostic or off-slit spectrum. Upload blocked.')
    if (metadata.get('PLACEMENT') == 'INSIDE' and metadata.get('UPLOAD') == 'MATCHED'
            and metadata.get('SPEC_SHA256') and metadata.get('ACQ_SHA256')
            and source == metadata.get('REQUESTED') == metadata.get('OBJECT')):
        return
    token = hashlib.sha256(contents.encode()).hexdigest()[:12]
    confirm = f'{source} {token}'
    if input(f"Review trace and placement for {metadata.get('OBJECT')}. Type {confirm} to confirm destination: ") != confirm:
        raise ValueError('Source review required')
    print('Reviewed destination', confirm)
