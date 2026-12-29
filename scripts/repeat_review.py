"""Cross-check repeat exposures without replacing their fluxes or masks."""

from pathlib import Path
import hashlib
import json
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d

if __package__:
    from .trace_review.contamination import joint_redshift
else:
    from trace_review.contamination import joint_redshift


def pair(a, b):
    """Match only adjacent native samples. Include interpolation in the diagonal noise."""
    x, y, v = a
    u, z, q = b
    i = np.searchsorted(u, x).clip(1, len(u) - 1)
    left, right = u[i - 1], u[i]
    ok = (left <= x) & (x <= right) & ((right - left) < 1.6 * np.median(np.diff(u)))
    f = (x - left) / (right - left)
    ref = (1 - f) * z[i - 1] + f * z[i]
    var = (1 - f) ** 2 * q[i - 1] + f**2 * q[i]
    result = []
    for lo, hi in [(4000, 5500), (5500, 7000), (7000, 9000)]:
        use = ok & (x >= lo) & (x < hi)
        if use.sum() < 40 or min(np.median(y[use]), np.median(ref[use])) <= 0:
            continue
        scale = np.median(y[use]) / np.median(ref[use])
        residual = (y[use] - scale * ref[use]) / np.sqrt(v[use] + var[use] * scale**2)
        result.append(
            dict(
                lo=lo,
                hi=hi,
                n=int(use.sum()),
                ratio=float(scale),
                scatter=float(1.4826 * np.median(abs(residual - np.median(residual)))),
                outliers=int((abs(residual) > 5).sum()),
            )
        )
    return result


def compare(panel, frames):
    series = []
    for file, t in panel["members"]:
        with fits.open(frames[file]["spec"]) as h:
            w, y, iv, m = [
                h[t].data["OPT_" + s].ravel()
                for s in ("WAVE", "FLAM", "FLAM_IVAR", "MASK")
            ]
            use = (
                (m == 1) & (iv > 0) & np.isfinite(w + y + iv) & (w > 3900) & (w < 9100)
            )
            if use.sum() < 100 or np.any(np.diff(w[use]) <= 0):
                continue
            series.append((file, (w[use], y[use], 1 / iv[use])))
    return [
        dict(first=series[0][0], second=file, bands=pair(series[0][1], values))
        for file, values in series[1:]
    ]


def aligned(items):
    """Orient the positive detector axis along the first slit. Require compatible geometry."""
    ref = items[0][2]
    selected = []
    for r, s, angle in items:
        delta = np.cos(np.deg2rad(angle - ref))
        if abs(delta) < np.cos(np.deg2rad(10)):
            continue
        selected.append((r, s, 1 if delta > 0 else -1))
    return selected


def epochs(frames, dest, day):
    """Use only hash-checked evidence from dated reports for the same matched trace target."""
    by_target = {}

    def add(identity, path, expected, date):
        if not identity.get("trace") or "pa_deg" not in identity:
            return
        if not path.resolve().is_relative_to(
            (dest.parent / date / "trace-review").resolve()
        ):
            return
        data = path.with_name("trace.npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            return
        r = json.loads(path.read_text())
        if (
            r["target"] not in targets
            or r["trace"] != identity["trace"]
            or r["placement"]
        ):
            return
        if r["basis"] not in ("Provisional system", "Other exposure seed"):
            return
        hashes = json.loads(path.with_name("hashes.json").read_text())
        if hashlib.sha256(data.read_bytes()).hexdigest() != hashes["trace.npz"]:
            return
        with np.load(data, allow_pickle=False) as store:
            samples = {
                k: store[k]
                for k in store
                if k.endswith(("_post_blend_profile", "_offset"))
                or k in ("w", "r10_counts", "r10_sigma")
            }
        r["day"] = date
        by_target.setdefault(r["target"], []).append((r, samples, identity["pa_deg"]))

    targets = {f["target"] for f in frames.values() if f.get("trace_review")}
    for f in frames.values():
        if f.get("trace_review"):
            path = f["trace_review"]["folder"] / "trace.json"
            add(f["identity"], path, hashlib.sha256(path.read_bytes()).hexdigest(), day)
    for path in sorted(dest.parent.glob("????-??-??/report.json")):
        if path.parent == dest:
            continue
        try:
            v = json.loads(path.read_text())["validation"]
            for name, meta in v.get("trace_review", {}).items():
                if meta.get("evidence"):
                    add(
                        v.get("identity", {}).get(name, {}),
                        Path(meta["evidence"]),
                        meta["sha256"],
                        path.parent.name,
                    )
        except (ValueError, KeyError, OSError, TypeError):
            continue
    output = {}
    for target, items in by_target.items():
        dates = {r["day"] for r, _, _ in items}
        if day not in dates or len(dates) < 2:
            continue
        items.sort(key=lambda i: (i[0]["day"], i[0]["raw"]))
        selected = aligned(items)
        entry = output[target] = dict(epochs=sorted(dates), pa_deg=items[0][2])
        if len(set(r["day"] for r, _, _ in selected)) < 2 or not any(
            r["day"] == day for r, _, _ in selected
        ):
            entry.update(reason="Different slit angles")
            continue
        seeds = [(1 + r["seed"]) * r["velocity_factor"] - 1 for r, _, _ in selected]
        if (
            np.ptp(seeds) > 0.0015
            or len({r["velocity_type"] for r, _, _ in selected}) != 1
        ):
            entry.update(reason="Incompatible line windows")
            continue
        entry["redshift"] = joint_redshift([(r, s) for r, s, _ in selected])
        entry["members"] = [
            dict(
                file=r["raw"],
                day=r["day"],
                sign=sign,
                snr=(
                    sign * r["slit"]["asymmetry"]["snr"]
                    if r.get("slit", {}).get("asymmetry")
                    else None
                ),
            )
            for r, _, sign in selected
        ]
        stem = (
            dest
            / "figures"
            / ("Epochs_" + hashlib.sha256(target.encode()).hexdigest()[:12])
        )
        if draw(selected, stem, entry["pa_deg"]):
            entry["figure"] = str(stem)
    return output


def draw(items, stem, pa):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if __package__:
        from .plot_style import savefig_light, set_plotparams, styled_legend, HIROSHIGE
    else:
        from plot_style import savefig_light, set_plotparams, styled_legend, HIROSHIGE
    labels = {
        "Halpha_NII": r"H$\alpha$ + [N II]",
        "SII": "[S II]",
        "Hbeta": r"H$\beta$",
        "OIII": "[O III]",
    }
    names = [
        g for g in labels if all(g + "_post_blend_profile" in s for _, s, _ in items)
    ]
    if not names:
        return False
    dates = sorted({r["day"] for r, _, _ in items})
    colors = (
        ["xkcd:dodger blue", "xkcd:red"]
        if len(dates) == 2
        else [HIROSHIGE(float(x)) for x in np.linspace(0.05, 0.95, len(dates))]
    )
    widths = [r["spatial_fwhm_px"] * r["scale_as"] for r, _, _ in items]
    grid = np.arange(-4, 4.01, 0.25)
    fig, axes = plt.subplots(
        len(names),
        1,
        figsize=(15, 4 * len(names) + 1),
        squeeze=False,
        layout="constrained",
    )
    try:
        for j, g in enumerate(names):
            ax = axes[j, 0]
            series = []
            for (r, s, sign), width in zip(items, widths):
                x = sign * s[g + "_offset"] * r["scale_as"]
                y = s[g + "_post_blend_profile"]
                sigma = np.sqrt(max(widths) ** 2 - width**2) / 2.355 / r["scale_as"]
                if sigma > 0.01:
                    den = gaussian_filter1d(
                        np.isfinite(y).astype(float), sigma, mode="constant"
                    )
                    y = np.where(
                        den > 0.95,
                        gaussian_filter1d(np.nan_to_num(y), sigma, mode="constant")
                        / np.maximum(den, 0.01),
                        np.nan,
                    )
                series.append(
                    np.interp(grid, x[::sign], y[::sign], left=np.nan, right=np.nan)
                )
            common = np.all(np.isfinite(series), axis=0)
            for d, color in zip(dates, colors):
                profiles = [y for y, (r, _, _) in zip(series, items) if r["day"] == d]
                data = np.mean(profiles, axis=0)
                data[~common] = np.nan
                if common.any() and np.max(abs(data[common])) > 0:
                    ax.plot(
                        grid, data / np.max(abs(data[common])), color=color, label=d
                    )
            ax.axvline(0, color=".4", ls="--", lw=1)
            ax.set_ylabel(labels[g])
            set_plotparams(ax, xticks=(1, 0.25), yticks=(0.5, 0.1))
            if j == 0:
                styled_legend(ax, loc="best", ncol=2)
                ax.set_title("Relative spatial profiles / common seeing proxy")
        ax.set_xlabel(rf"Offset from trace toward PA {pa:.1f}$^\circ$ (arcsec)")
        savefig_light(fig, stem)
        return True
    finally:
        plt.close(fig)


def trace_plot(frame, folder):
    """Put open, through-slit and spectral profiles in the same detector coordinates."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if __package__:
        from .plot_style import savefig_light, set_plotparams, styled_legend
    else:
        from plot_style import savefig_light, set_plotparams, styled_legend
    match = frame["identity"]
    visit = frame["visit"]
    slit = next(p for p in visit["files"] if p.name == visit["stem"] + "_slit.fits")
    op = slit.with_name(visit["stem"] + "_open.fits")
    h = fits.getheader(frame["raw"])
    data, sh = fits.getdata(slit, header=True)
    image = fits.getdata(op)
    x0 = int(sh["DETWIN1"].split(":")[0].strip("[ ")) - int(
        h["DETWIN1"].split(":")[0].strip("[ ")
    )
    cen = visit["midrow_zero_based"]

    def collapse(arr, y, dx):
        row = int(round(y))
        profile = np.nanmedian(arr[row - 2 : row + 3].astype(float), axis=0)
        return (np.arange(len(profile)) + dx + x0 + 0.5) / h["DETXBIN"] - 0.5, profile

    with fits.open(frame["image"]) as hd:
        diff = hd["DET01-SCIIMG"].data - hd["DET01-SKYMODEL"].data
        use = (
            (hd["DET01-BPMMASK"].data == 0)
            & (hd["DET01-WAVEIMG"].data > 5000)
            & (hd["DET01-WAVEIMG"].data < 8000)
        )
        spectrum = np.ma.median(np.ma.array(diff, mask=~use), axis=0).filled(np.nan)
    profiles = [
        collapse(image, cen - visit["pointing_dy_pix"], visit["pointing_dx_pix"]),
        collapse(data, cen, 0),
        (np.arange(len(spectrum)), spectrum),
    ]
    stem = folder / ("TraceMatch_" + frame["raw"].stem)
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), layout="constrained")
    try:
        for i, ((x, y), ax) in enumerate(zip(profiles, axes)):
            use = abs(x - match["expected_px"]) < 50
            ax.plot(x[use], y[use], color=".25")
            ax.axvline(
                match["expected_px"],
                color="xkcd:dodger blue",
                ls="--",
                label="Expected target",
            )
            ax.axvline(match["peak_px"], color="xkcd:red", ls=":", label="Slit peak")
            for t, meta in frame["traces"].items():
                if meta["pos"] is not None:
                    ax.axvline(meta["pos"], color=".4", lw=1, alpha=0.7)
            ax.set_xlim(match["expected_px"] - 50, match["expected_px"] + 50)
            ax.set_ylabel(["Open (ADU)", "Slit (ADU)", "Spectrum (counts)"][i])
            set_plotparams(ax, xticks=(20, 5), yticks=None)
        styled_legend(axes[0], ncol=2, loc="best")
        axes[2].set_xlabel("Spatial pixel / grey lines mark extracted traces")
        savefig_light(fig, stem)
        return stem
    finally:
        plt.close(fig)
