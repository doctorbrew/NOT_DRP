"""Blind holds on synthetic rectified frames and PypeIt rejection. No observed flux edits."""

import json, os
from pathlib import Path
import numpy as np
from scipy.special import betaln
from pypeit.spectrographs.util import load_spectrograph
from scripts.trace_review.contamination import decompose
from scripts import coadd_qc


def spatial(seed, stretch, corr, center, signal):
    rng = np.random.default_rng(seed)
    w = np.arange(6300.0, 6800.0, 3.5)
    x = np.arange(-28, 29)
    fwhm = 4.5 * (w / 6000) ** -0.2
    a = stretch * fwhm[:, None] / (2 * np.sqrt(2 ** (1 / 3.4) - 1))
    point = (1 + (x / a) ** 2) ** (-3.4) / (a * np.exp(betaln(0.5, 2.9)))
    profile = np.exp(-0.5 * ((w - 6564.61) / 30) ** 2)
    host = np.exp(-4 * np.log(2) * ((x - center) / 26) ** 2)
    noise = rng.normal(size=point.shape)
    noise = (noise + corr * np.roll(noise, 1, axis=0)) / np.hypot(1, corr)
    data = (
        (100 + signal * profile[:, None]) * point
        + noise
        + host * (5 + 25 * np.exp(-0.5 * ((w[:, None] - 6585) / 7) ** 2))
        + x * 0.04
    )
    data[rng.random(size=data.shape) < 0.01] = np.nan
    samples = {}
    decompose(
        dict(
            wave_vacuum=w,
            trace=np.full(w.shape, 28.0),
            rectified_sky_subtracted=data,
            rectified_variance=np.ones_like(data),
            sky_valid=np.ones(len(w), bool),
        ),
        dict(seeing_px=4.5),
        samples,
    )
    use = samples["point_supported"] & (abs(w - 6585) > 22)
    y = samples["point_counts"][use]
    err = samples["point_error"][use]
    design = (
        np.column_stack([np.ones(len(y)), (w[use] - 6500) / 500, profile[use]])
        / err[:, None]
    )
    cov = np.linalg.inv(design.T @ design)
    val = (cov @ design.T @ (y / err))[-1]
    return val, np.sqrt(cov[-1, -1])


def holdout():
    for stretch, corr, center in [(1, 0, 0), (0.9, 0.35, 7), (1.1, 0.35, -7)]:

        def sample(start, signal):
            return np.array(
                [
                    spatial(i, stretch, corr, center, signal)
                    for i in range(start, start + 100)
                ]
            )

        train = sample(0, 0)
        threshold = np.quantile(train[:, 0], 0.95)
        blank = sample(100, 0)
        line = sample(200, 6)
        yield dict(
            psf_ratio=stretch,
            correlation_weight=corr,
            offset=center,
            false_positive=float(np.mean(blank[:, 0] > threshold)),
            recovery=float(np.mean(line[:, 0] > threshold)),
            median_amplitude_ratio=float(np.median(line[:, 0]) / 6),
            conditional_coverage=float(np.mean(line[:, 0] + 1.645 * line[:, 1] >= 6)),
        )


def coadd():
    par = load_spectrograph("not_alfosc").default_pypeit_par()["coadd1d"]
    for width in (6.0, 40.0):
        for shift in (0.0, 1.5):
            for spike in (False, True):
                waves = [np.arange(4000.0, 9000.0, 3.5) + d for d in (0, shift)]
                flux = [
                    10 + 8 * np.exp(-0.5 * ((w - 6565) / width) ** 2) for w in waves
                ]
                if spike:
                    flux[0][np.argmin(abs(waves[0] - 6565))] += 100
                prepared = coadd_qc.prepare(
                    waves,
                    flux,
                    [np.ones_like(w) * 4 for w in waves],
                    [np.ones_like(w, bool) for w in waves],
                    par,
                )
                for guard in (False, True):
                    (_, wave, y, iv, good), info = coadd_qc.reject(
                        prepared, par, corrected=True, spike_guard=guard
                    )
                    use = (abs(wave - 6565) < 4 * width) & good
                    area = np.sum((y[use] - 10) * np.diff(prepared[0])[use])
                    yield dict(
                        width=width,
                        shift=shift,
                        spike=spike,
                        guard=guard,
                        state=info["state"],
                        area_ratio=float(area / (8 * width * np.sqrt(2 * np.pi))),
                    )


if __name__ == "__main__":
    result = dict(coadd=list(coadd()), spatial=list(holdout()))
    (Path(os.environ["DRP_OUTPUT"]) / "injections.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
