"""Audit PypeIt 3.0.0 ALFOSC rejection without replacing the production coadd."""
from pathlib import Path
import hashlib
import json
import tempfile

import click
import numpy as np
from astropy.io import fits


def mask_state(history):
    """Compare entire masks. Equal rejection counts alone do not imply convergence."""
    current = history[-1]
    for i in range(len(history)-2, -1, -1):
        if np.array_equal(history[i], current):
            period = len(history) - 1 - i
            return ('stable' if period == 1 else 'cycle'), period
    return 'limit', None


def prepare(waves, fluxes, ivars, masks, par):
    """Match the pinned engine's linear grid, smoothing, S/N weights and rescaling."""
    from pypeit.core import coadd
    from pypeit.core.wavecal import wvutils

    waves, fluxes, ivars = [[np.asarray(x, dtype=float) for x in group]
                            for group in (waves, fluxes, ivars)]
    edges, mid, _ = wvutils.get_wave_grid(waves=waves, gpms=masks, wave_method='linear')
    smooth = int(np.round(.1 * np.mean([np.count_nonzero(w > 1) for w in waves])))
    sn, weights = coadd.sn_weights(fluxes, ivars, masks, sn_smooth_npix=smooth,
                                   weight_method=par['weight_method'])
    scaled, variance_inv, _, _ = coadd.scale_spec_stack(
        edges, mid, waves, fluxes, ivars, masks, sn, weights,
        **{key: par[key] for key in ('ref_percentile', 'maxiter_scale', 'sigrej_scale',
                                     'scale_method', 'sn_min_polyscale', 'sn_min_medscale')})
    return edges, mid, waves, scaled, variance_inv, masks, weights


def isolated_spikes(edges, wave, values, inv, initial):
    """Flag positive spikes only with a unique, closely aligned second measurement."""
    if wave.shape[1] != 2:
        raise ValueError('The experimental spike guard requires two exposures')
    flags = np.zeros_like(initial)
    bins = np.searchsorted(edges, wave, side='right') - 1
    usable = (initial & (inv > 0) & np.isfinite(values) & np.isfinite(inv)
              & (bins >= 0) & (bins < len(edges)-1))
    # Map each unambiguous grid cell to the contributing rows in both exposures.
    rows = np.full((len(edges)-1, 2), -1, dtype=int)
    for j in (0, 1):
        ids = np.flatnonzero(usable[:, j])
        index = bins[ids, j]
        unique = np.bincount(index, minlength=len(rows))[index] == 1
        rows[index[unique], j] = ids[unique]
    cells = np.flatnonzero((rows >= 0).all(axis=1))
    cells = cells[abs(wave[rows[cells, 0], 0] - wave[rows[cells, 1], 1])
                  < .5 * np.diff(edges)[cells]]
    for j in (0, 1):
        i, peer = rows[cells, j], rows[cells, 1-j]
        noise = np.sqrt(1/inv[i, j] + 1/inv[peer, 1-j])
        high = values[i, j] - values[peer, 1-j] > 5 * noise
        for row in i[high & (i >= 2) & (i < len(wave)-2)]:
            near = row + np.array([-2, -1, 1, 2])
            if not usable[near, j].all():
                continue
            if np.max(abs(wave[near, j] - wave[row, j])) > 3 * np.median(np.diff(edges)):
                continue
            # Both immediate neighbours must also fall below the peak.
            local = max(np.median(values[near, j]), values[row-1, j], values[row+1, j])
            flags[row, j] = (values[row, j] - local) * np.sqrt(inv[row, j]) > 6
    return flags


def reject(prepared, par, corrected=False, limit=20, spike_guard=False):
    """Replay the stock mask decisions or test measured wavelengths and sticky rejection."""
    from pypeit import utils
    from pypeit.core import coadd, pydl

    edges, mid, waves, flux, ivar, masks, weights = prepared
    wave, lengths = utils.explist_to_array(waves, pad_value=0.)
    values, _ = utils.explist_to_array(flux, pad_value=0.)
    inv, _ = utils.explist_to_array(ivar, pad_value=0.)
    initial, _ = utils.explist_to_array(masks, pad_value=False)

    def stack(mask):
        good = utils.array_to_explist(mask, nspec_list=lengths)
        return coadd.compute_stack(edges, waves, flux, ivar, good, weights)

    if limit < 1:
        raise ValueError('Expected a positive rejection limit')
    spikes = np.zeros_like(initial)
    if spike_guard:
        spikes = isolated_spikes(edges, wave, values, inv, initial)
    history = [initial & ~spikes]
    for _ in range(limit):
        current = history[-1]
        centers, model, model_ivar, valid, _ = stack(current)
        coords = np.where(valid, centers, mid) if corrected else mid
        if not np.all(np.diff(coords) > 0):
            raise ValueError('Non-monotonic stack coordinates')
        native, native_ivar, good, _ = coadd.interp_spec(wave, coords, model, model_ivar, valid)
        errors, *_ = coadd.update_errors(values, inv, current, native, native_ivar,
                                         good, sn_clip=par['sn_clip'])
        new, _ = pydl.djs_reject(values, native, outmask=current.copy(), inmask=history[0],
                                  invvar=errors, lower=par['lower'], upper=par['upper'],
                                  maxrej=par['maxrej'], sticky=corrected)
        history.append(new.copy())
        state, period = mask_state(history)
        if period is not None:
            break

    if state == 'cycle':
        changing = np.any(np.array(history[-period:]) != history[-1], axis=0)
    else:
        changing = history[-1] != history[-2]

    def pixels(mask):
        return [dict(exposure=int(j+1), index=int(i), wave_A=float(wave[i, j]))
                for i, j in zip(*np.where(mask))]

    info = dict(state=state, period=period, passes=len(history)-1,
                rejected_per_pass=[int((initial & ~m).sum()) for m in history[1:]],
                changing=pixels(changing), rejected_at_stop=pixels(initial & ~history[-1]))
    if corrected:
        info["spikes"] = pixels(spikes)
    result = (mid, *stack(history[-1])[:4]) if corrected else None
    return result, info


def replay(prepared, par, limit=20):
    """Preserve the original report-only API."""
    return reject(prepared, par, limit=limit)[1]


def load(inputs):
    import pypeit
    from pypeit.coadd1d import CoAdd1D
    from pypeit.spectrographs.util import load_spectrograph

    if pypeit.__version__ != '3.0.0':
        raise ValueError('This rejection experiment requires PypeIt 3.0.0')
    files = [str(Path(p).resolve()) for p, _ in inputs]
    if len(set(files)) != len(files):
        raise ValueError('Duplicate inputs')
    headers = [fits.getheader(p) for p in files]
    attrs = ('PYP_SPEC', 'DISPNAME', 'BINNING', 'DECKER', 'TARGET')
    keys = {tuple(h[k] for k in attrs) for h in headers}
    if len(keys) != 1 or next(iter(keys))[:2] != ('not_alfosc', 'Grism_4'):
        raise ValueError('Expected one ALFOSC Grism 4 target and setup')
    spec = load_spectrograph('not_alfosc', pypeit_fits=True)
    obj = CoAdd1D.get_instance(files, [t for _, t in inputs], spectrograph=spec)
    obj.waves, obj.fluxes, obj.ivars, obj.gpms, obj.headers = obj.load()
    obj.gpm_exp, *arrays = obj.check_exposures()
    if not all(obj.gpm_exp):
        raise ValueError('At least one selected exposure was unusable')
    return obj, arrays


def save_trial(obj, output, *, single=False, spike_guard=False):
    """Mark the FITS as diagnostic before making it visible to product discovery."""
    path = Path(output)
    if path.suffix.lower() != '.fits':
        raise ValueError('Use a .fits filename for the experimental spectrum')
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        obj.order_stacks = None
        obj.save(str(staged), overwrite=False)
        with fits.open(staged, mode='update') as hdus:
            header = hdus[0].header
            header['QAONLY'] = (True, 'Diagnostic spectrum, excluded from science exports')
            if single:
                header.add_history('NOT_DRP single trace on native grid, no coadd or rejection')
            else:
                header['SPKGRD'] = (spike_guard, 'Two-exposure spike guard enabled')
                header.add_history('NOT_DRP experimental coadd: weighted wavelengths, sticky rejection')
        path.hardlink_to(staged)


def audit(inputs, output=None, spike_guard=False, *, experimental=False):
    if not inputs:
        raise ValueError('Provide at least one exposure')
    if spike_guard and len(inputs) != 2:
        raise ValueError('The experimental spike guard requires two exposures')
    obj, arrays = load(inputs)
    if len(inputs) == 1:
        if output:
            wave, flux, ivar, mask = (group[0] for group in arrays)
            obj.wave_grid_mid = obj.wave_coadd = wave
            obj.flux_coadd, obj.ivar_coadd = flux, ivar
            obj.gpm_coadd = (mask & np.isfinite(wave) & (wave > 1) & np.isfinite(flux)
                             & np.isfinite(ivar) & (ivar > 0))
            save_trial(obj, output, single=True)
        return dict(state='single', passes=0)
    prepared = prepare(*arrays, obj.par)
    stock = replay(prepared, obj.par)
    if not (experimental or output or spike_guard):
        return stock
    result, trial = reject(prepared, obj.par, corrected=True, spike_guard=spike_guard)
    if output:
        if trial['state'] != 'stable':
            raise ValueError('Experimental rejection did not converge')
        obj.wave_grid_mid, obj.wave_coadd, obj.flux_coadd, obj.ivar_coadd, obj.gpm_coadd = result
        save_trial(obj, output, spike_guard=spike_guard)
    return dict(stock=stock, experimental=trial)


@click.command()
@click.option('--input', 'inputs', multiple=True, required=True,
              type=(click.Path(exists=True, dir_okay=False), str), help='Repeat FILE TRACE for each exposure.')
@click.option('--report', required=True, type=click.Path(path_type=Path, dir_okay=False))
@click.option('--experimental', is_flag=True, help='Compare sticky rejection with stock masks in JSON.')
@click.option('--experimental-output', type=click.Path(path_type=Path, dir_okay=False),
              help='Optional new FITS file. For validation only.')
@click.option('--spike-guard', is_flag=True, help='Test isolated spikes on a pair of exposures.')
def main(inputs, report, experimental, experimental_output, spike_guard):
    """Report exact rejection cycles and the affected input wavelengths."""
    if report.exists() or (experimental_output and (experimental_output.exists()
                            or report.resolve() == experimental_output.resolve())):
        raise click.UsageError('Use fresh, distinct output paths')
    try:
        result = audit(inputs, experimental_output, spike_guard, experimental=experimental)
        if 'stock' not in result:
            result = dict(stock=result)
        with report.open('x') as stream:
            json.dump(dict(inputs=inputs, **result), stream, indent=2, allow_nan=False)
        click.echo(result['stock']['state'])
    except (ValueError, KeyError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


def replay_identity(inputs, output):
    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    return dict(
        coadd_sha256=digest(output),
        inputs=[[Path(p).name, str(trace), digest(p)] for p, trace in inputs],
    )


def record_replay(inputs, output):
    """Record an extended replay without modifying PypeIt's coadd or masks."""
    if __package__:
        from .spectrum_inputs import coadd_inputs
    else:
        from spectrum_inputs import coadd_inputs
    path = Path(output)
    header = fits.getheader(path)
    if (header.get("PYP_SPEC"), header.get("DISPNAME")) != ("not_alfosc", "Grism_4"):
        return
    if coadd_inputs(header.get("HISTORY", [])) != [
        (Path(p).name, trace) for p, trace in inputs
    ]:
        raise ValueError("Selected coadd inputs changed")
    identity = replay_identity(inputs, path)
    result = audit(inputs)
    if identity != replay_identity(inputs, path):
        raise ValueError("Coadd or input changed during audit")
    dest = path.with_name(path.name + ".rejection.json")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        staged.write_text(
            json.dumps(dict(**identity, stock=result), indent=2, allow_nan=False)
        )
        staged.replace(dest)
    return result


def read_replay(inputs, output):
    path = Path(output)
    dest = path.with_name(path.name + ".rejection.json")
    if not dest.is_file():
        return
    record = json.loads(dest.read_text())
    stock = record.pop("stock")
    if not isinstance(stock.get("passes"), int) or not isinstance(
        stock.get("changing"), list
    ):
        raise ValueError("Incomplete rejection report")
    if record != replay_identity(inputs, path) or stock["state"] not in (
        "stable",
        "cycle",
        "limit",
    ):
        raise ValueError("Stale rejection report")
    return stock


def stabilize(inputs, output, overwrite=False, *, spike_guard=False):
    """Use monotone rejection only on a demonstrated cycle. Never reinstate bad pixels."""
    obj, arrays = load(inputs)
    prepared = prepare(*arrays, obj.par)
    stock = replay(prepared, obj.par)
    if stock["state"] == "stable":
        return False
    if stock["state"] != "cycle":
        raise ValueError("Rejection did not converge or repeat within 20 passes")
    result, trial = reject(prepared, obj.par, corrected=True, spike_guard=spike_guard)
    if trial["state"] != "stable":
        raise ValueError("Permanent rejection failed to converge")
    mid, wave, flux, ivar, good = result
    if (
        not good.any()
        or not np.all(np.isfinite(wave[good] + flux[good] + ivar[good]))
        or np.any(ivar[good] <= 0)
        or np.any(np.diff(wave[good]) <= 0)
    ):
        raise ValueError("Invalid stable stack")
    obj.wave_grid_mid, obj.wave_coadd, obj.flux_coadd, obj.ivar_coadd, obj.gpm_coadd = (
        result
    )
    obj.order_stacks = None
    path = Path(output)
    if path.resolve() in {Path(name).resolve() for name, _ in inputs}:
        raise ValueError("Cannot replace an input")
    if path.suffix.lower() != ".fits":
        raise ValueError("Use a .fits filename")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        obj.save(str(staged), overwrite=False)
        with fits.open(staged, mode="update") as hdus:
            header = hdus[0].header
            header["REJMODE"] = "STICKY"
            header["REJPER"] = stock["period"]
            header["SPIKEGRD"] = spike_guard
            if spike_guard:
                header["SPIKES"] = json.dumps([[p["exposure"],p["index"]] for p in trial["spikes"]])
            header["REJPASS"] = trial["passes"]
            header.add_history(
                "NOT_DRP cycle recovery: weighted wavelengths, permanent rejection"
            )
            # Preserve the two-HDU OneSpec layout required by telluric correction.
            for name, pixels in [
                ("REJCYCLE", stock["changing"]),
                ("REJFINAL", trial["rejected_at_stop"]),
            ]:
                header[name] = json.dumps(
                    [[p["exposure"], p["index"]] for p in pixels], separators=(",", ":")
                )
        if overwrite:
            staged.replace(path)
        else:
            path.hardlink_to(staged)
    return True


if __name__ == "__main__":
    main()
