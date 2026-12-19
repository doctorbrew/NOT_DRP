import unittest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from plot_snr import signal_to_noise


class SignalTests(unittest.TestCase):
    def test_sigma_and_ivar_agree_with_gaps(self):
        data = np.rec.fromarrays([[6., -6., 1., 1., 1.], [2., 2., 0., np.inf, 1.],
                                  [.25, .25, 0., np.nan, 1.], [1, 1, 1, 1, 0]],
                                 names='OPT_FLAM,sigma,ivar,OPT_MASK')
        for column in ('sigma', 'ivar'):
            snr = signal_to_noise(data, 'OPT_FLAM', column, column == 'ivar')
            np.testing.assert_allclose(snr, [3., -3., np.nan, np.nan, np.nan])
