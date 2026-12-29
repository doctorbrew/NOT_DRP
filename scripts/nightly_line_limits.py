"""One-sided limits on unresolved excesses in the existing flash-line windows."""

import numpy as np

if __package__:
    from .trace_review import clear_sky, emission, halpha, pixel_edges
else:
    from trace_review import clear_sky, emission, halpha, pixel_edges


def window_limit(w, y, error, z, width, definition, draws=2000):
    """Inject a unit-area unresolved line, including leakage into the sidebands."""
    measurement = emission.feature(w, y, error, z, width, definition)
    if "reason" in measurement:
        return dict(reason=measurement["reason"])
    if abs(measurement["snr"]) >= 3:
        return dict(reason="Significant window excess or deficit")
    centre, left, right = definition
    rest = w / (1 + z)
    core = abs(rest - centre) <= max(13, 0.8 * width / (1 + z))
    side = (
        clear_sky(w)
        & np.isfinite(y + error)
        & (error > 0)
        & (
            ((rest >= left[0]) & (rest <= left[1]))
            | ((rest >= right[0]) & (rest <= right[1]))
        )
    )
    # The band integral minus the refitted continuum is linear in all retained
    # pixels. A single weight vector implements the refit for every injection.
    design = np.column_stack([np.ones(len(w)), rest - centre])
    scale = max(1.0, np.sqrt(measurement["side_chi2red"]))
    weights = np.zeros(len(w))
    weights[core] = 1.0
    weights[side] = (
        -(design[core].sum(0) @ np.linalg.pinv(design[side] / error[side, None]))
        / error[side]
    )
    used = core | side
    profile = halpha.gaussian(pixel_edges(w), centre * (1 + z), width / 2.355)
    gain = weights @ profile
    if not gain > 0.75:
        return dict(reason="Low line coverage")
    noise = error[used] * np.where(side[used], scale, 1.0)
    rng = np.random.default_rng(8145)
    background = rng.normal(size=(draws, len(noise))) * noise
    measured = measurement["counts"]
    null = background @ weights[used]
    upper = (max(0.0, measured) - np.quantile(null, 0.05)) / gain
    holdout = rng.normal(size=background.shape) * noise
    recovered = (holdout + upper * profile[used]) @ weights[used]
    return dict(
        upper_counts=float(upper),
        fraction=float(np.mean(recovered > measured)),
        fwhm_A=width,
        draws=draws,
        seed=8145,
        retained_fraction=float(gain),
    )


def unresolved(record, samples):
    """Require a placed spectrum, an independent seed and local arc support."""
    if (
        record.get("placement") != ""
        or record.get("basis") not in ("Provisional system", "Other exposure seed")
        or "emission" not in record
    ):
        return {}
    z = record["seed"]
    result = {}
    for name, definition in emission.FEATURES.items():
        local = samples["lsf_values"][
            abs(samples["lsf_wave"] - definition[0] * (1 + z)) < 350
        ]
        local = local[np.isfinite(local) & (local > 0)]
        if len(local) < 3:
            result[name] = dict(reason="No local resolution")
            continue
        result[name] = window_limit(
            samples["w"],
            samples["em_contrast"],
            samples["em_contrast_err"],
            z,
            float(np.median(local)),
            definition,
        )
    return result
