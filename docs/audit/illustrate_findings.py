"""Synthetic audit illustrations; never reads or changes observing data.

Run with the installed plot-style skill:
    python docs/audit/illustrate_findings.py --style-dir /path/to/plot-style
Requires numpy, matplotlib, SciencePlots, pypalettes, and LaTeX.
The examples illustrate mechanisms, not measured errors in NOT observations.
"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--style-dir', type=Path,
                    default=Path.home() / '.agents/skills/plot-style')
args = parser.parse_args()
sys.path.insert(0, str(args.style_dir))
from plot_style import set_plotparams, styled_legend, savefig_light

OUT = Path(__file__).resolve().parent / 'figures'
RED, BLUE = 'xkcd:red', 'xkcd:dodger blue'


def canvas(title):
    fig, axes = plt.subplots(2, 2, figsize=(18, 14), layout='constrained')
    fig.suptitle(title + '\nSynthetic examples; not observing data', fontsize=24)
    return fig, axes.ravel()


def finish(ax, title, xlabel, ylabel, xlim, ylim, ticks):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=xlim, ylim=ylim)
    set_plotparams(ax, xticks=ticks, yticks=None)
    styled_legend(ax, loc='upper left', bbox_to_anchor=(0, 1.0))


def save(fig, name):
    savefig_light(fig, OUT / name)
    # A portable image for the inline viewer, in addition to the required exports.
    fig.savefig(OUT / (name + '.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)


fig, ax = canvas('NOT DRP / Calibration and spectrum selection')
pixel = np.linspace(0, 1000, 300)
ax[0].plot(pixel, 4000 + 4 * pixel, color=BLUE, label='Science grism (toy solution)')
ax[0].plot(pixel, 4200 + 3 * pixel, color=RED, label='Different calibration grism')
finish(ax[0], '1. Matching sky position does not match the setup',
       'Detector pixel', r'Wavelength ($\mathrm{\AA}$)', (0, 1000), (3500, 10000), (250, 50))
w = np.linspace(4000, 8000, 500)
source = 1 + .4 * np.exp(-.5 * ((w - 6100) / 160)**2)
ratio = .6 + .8 * (w - 4000) / 4000
ax[1].plot(w, source, color=BLUE, label='Compatible response')
ax[1].plot(w, source * ratio, color=RED, label='Incompatible response (toy ratio)')
finish(ax[1], '2. A wrong sensitivity curve changes spectral shape',
       r'Wavelength ($\mathrm{\AA}$)', 'Flux (arbitrary units)', (4000, 8000), (.3, 2.2), (1000, 200))
other = .5 + .8 * np.exp(-.5 * ((w - 5200) / 100)**2)
ax[2].plot(w, source, color=BLUE, label='Requested trace')
ax[2].plot(w, other, color=RED, label='First extension fallback')
finish(ax[2], '3. Falling back to HDU 1 can change the object',
       r'Wavelength ($\mathrm{\AA}$)', 'Flux (arbitrary units)', (4000, 8000), (.2, 2.2), (1000, 200))
bad = source.copy()
bad[290] = 3.2
good = bad.copy()
good[290] = np.nan
ax[3].plot(w, bad, color=RED, label='Mask ignored')
ax[3].plot(w, good, color=BLUE, label='Bad pixel excluded')
finish(ax[3], '4. A rejected pixel can masquerade as emission',
       r'Wavelength ($\mathrm{\AA}$)', 'Flux (arbitrary units)', (5800, 6600), (.7, 4.4), (200, 50))
save(fig, 'calibration_and_selection')

fig, ax = canvas('NOT DRP / Uncertainties, coaddition, and signal-to-noise')
x = np.arange(6)
values = np.array([1., 1.1, .9, 1.2, 1., 1.05])
sigma = np.array([.15, .12, .2, .14, .2, .1])
ax[0].errorbar(x, values, yerr=sigma, fmt='none', ecolor=BLUE, alpha=.4,
               elinewidth=.7, capsize=3, capthick=.5)
ax[0].plot(x, values, 'o', color=BLUE, mfc='white', mew=1.8, label=r'$\sigma=1/\sqrt{\mathrm{ivar}}$')
ax[0].plot(x + .15, values, 'o', color=RED, mfc='white', mew=1.8, label='Offline zero-error export')
finish(ax[0], '5. Zero uncertainty falsely implies exact measurements',
       'Synthetic pixel index', 'Flux (arbitrary units)', (-.4, 5.7), (.5, 1.9), (1, .2))
w1 = np.linspace(4950, 5050, 201)
w2 = w1 + 8
line = lambda wave: 1 + np.exp(-.5 * ((wave - 5000) / 5)**2)
indexed = .5 * (line(w1) + line(w2))
aligned = .5 * (line(w1) + np.interp(w1, w2, line(w2), left=np.nan, right=np.nan))
ax[1].plot(w1, indexed, color=RED, label='Combined by array index')
ax[1].plot(w1, aligned, color=BLUE, label='Aligned grids (illustration)')
finish(ax[1], '6. Shifted grids displace and broaden a line',
       r'Wavelength ($\mathrm{\AA}$)', 'Flux (arbitrary units)', (4975, 5025), (.9, 2.6), (10, 2))
errors = np.array([.1, .4])
old = 2 / errors
new = 1 / errors**2
ax[2].bar(np.arange(2) - .18, old / old.sum(), width=.36, color=RED, label=r'Legacy $2/\sigma$ weights')
ax[2].bar(np.arange(2) + .18, new / new.sum(), width=.36, color=BLUE, label=r'Inverse variance $1/\sigma^2$')
finish(ax[2], '7. Ratio weights overvalue noisy measurements',
       'Ratio uncertainty', 'Fraction of total weight', (-.6, 1.6), (0, 1.35), (1, .2))
ax[2].set_xticks([0, 1], [r'$\sigma=0.1$', r'$\sigma=0.4$'])
ivar = np.linspace(.25, 16, 200)
ax[3].plot(ivar, 10 * ivar, color=RED, label=r'Legacy: $F\,\mathrm{ivar}$')
ax[3].plot(ivar, 10 * np.sqrt(ivar), color=BLUE, label=r'Correct: $F\sqrt{\mathrm{ivar}}$')
finish(ax[3], r'8. Inverse variance is not inverse standard deviation',
       'Inverse variance (arbitrary units)', r'S/N for fixed $F=10$', (0, 16), (0, 220), (4, 1))
save(fig, 'errors_coaddition_and_snr')

fig, ax = canvas('NOT DRP / Provenance, coordinates, and parameter meaning')
ax[0].bar([0], [1800], color=RED, width=.6, label='All three dataset exposures')
ax[0].bar([1], [600], color=BLUE, width=.6, label='One exported input exposure')
finish(ax[0], '9. Dataset totals can overstate the exported exposure',
       'Metadata source', 'Integration time (s)', (-.6, 1.6), (0, 2700), (1, .2))
ax[0].set_xticks([0, 1], ['Dataset', 'Actual input'])
cropped = np.linspace(0, 1100, 200)
ax[1].plot(cropped, cropped - 900, color=RED, label='Original reference pixel retained')
ax[1].plot(cropped, cropped - 300, color=BLUE, label='Reference pixel shifted by crop')
finish(ax[1], '10. Cropping 600 columns requires coordinate updates',
       'Pixel in cropped image', 'Offset from reference (pixels)', (0, 1100), (-1000, 1400), (250, 50))
dw = np.linspace(-500, 500, 2001)
ax[2].plot(dw, 1 - .5 * np.exp(-4 * np.log(2) * (dw / 750)**2), color=RED, label=r'$R=10$: FWHM $=750\,\mathrm{\AA}$')
ax[2].plot(dw, 1 - .5 * np.exp(-4 * np.log(2) * (dw / 10)**2), color=BLUE, label=r'$R=750$: FWHM $=10\,\mathrm{\AA}$')
finish(ax[2], '11. Resolving power is not a width in Angstrom',
       r'Offset from $7500\,\mathrm{\AA}$ ($\mathrm{\AA}$)', 'Toy absorption profile', (-500, 500), (.4, 1.4), (250, 50))
wave = np.array([5000., 5002., 5004., 5006., 5008.])
flux = np.array([1., 1.2, 1.8, 1.3, 1.])
order = np.array([0, 3, 1, 4, 2])
ax[3].plot(wave[order], flux[order], color=RED, label='Unsorted input order')
ax[3].plot(wave, flux, color=BLUE, label='Sorted wavelength order')
finish(ax[3], '12. Sorted wavelengths prevent invalid interpolation paths',
       r'Wavelength ($\mathrm{\AA}$)', 'Flux (arbitrary units)', (4999, 5009), (.7, 2.5), (2, .5))
save(fig, 'provenance_and_parameters')
print('Saved three synthetic figures as PDF, 300 dpi JPG, and PNG in', OUT)
