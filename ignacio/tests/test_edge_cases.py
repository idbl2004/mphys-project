"""
Three edge cases in the shared tools, none of which any result so far has met. Run from ignacio/ with:
python -m pytest tests/test_edge_cases.py -q

- covariance(): for a soft Comptonized the Hessian's diagonal point two steps away could lie below an index of -2, where the model
  grows as exp(+E/E0) and -2 ln L explodes, and the index's error came out as zero. Its steps are now halved there, and only there.
- data_gaps(): the bin "after" a gap was always the next bin, which for a gap longer than a bin lies inside the gap. A long gap now
  takes the bin after the one where it ends; short gaps keep what they had.
- fit_model(): a first start whose fit gave NaN could never be replaced, because nothing is smaller than NaN.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gdt.core.spectra.functions import Band, Comptonized

import lightcurve_tools as L
from settings import BURST_ID, CODE_DIR, FIT_RANGE_BGO, FIT_RANGE_NAI, SPECTRAL_DETECTORS
from spectral_fit_tools import channel_mask, covariance, covariance_steps, fit_model, load_spectra, scaled_starts, simulate_pha


@pytest.fixture(scope="module")
def precursor():
    phas, baks, rsps = load_spectra(CODE_DIR / "spectra", BURST_ID, SPECTRAL_DETECTORS)
    masks = [channel_mask(r, FIT_RANGE_BGO if d.startswith("b") else FIT_RANGE_NAI) for r, d in zip(rsps, SPECTRAL_DETECTORS)]
    return phas, baks, rsps, masks


def test_an_ordinary_fit_keeps_its_steps(precursor):
    phas, baks, rsps, masks = precursor
    band = Band()
    fit = fit_model(phas, baks, rsps, masks, band, scaled_starts(band, phas, baks, rsps, masks, [[1.0, 170.0, -0.6, -3.0, 100.0]]),
                    polish=True)
    x = np.asarray(fit.parameters, dtype=float)
    as_before = np.minimum(1.0 / np.sqrt(np.abs(np.diag(fit.hessian))), 0.1 * np.abs(x) + 1e-6)
    assert np.array_equal(covariance_steps(fit), as_before)


def test_a_soft_comptonized_gets_an_index_error(precursor):
    # the case that showed it: a faint Comptonized with index -1.9 through GRB 230307A's precursor responses, first draw of seed 7
    phas, baks, rsps, masks = precursor
    rng = np.random.default_rng(7)
    fake = [simulate_pha(p, b, r, Comptonized(), [0.01, 30.0, -1.9, 100.0], rng) for p, b, r in zip(phas, baks, rsps)]
    cpl = Comptonized()
    starts = scaled_starts(cpl, fake, baks, rsps, masks, [[1.0, e, a, 100.0] for e in (30.0, 100.0, 300.0) for a in (-1.0, -1.5)])
    fit = fit_model(fake, baks, rsps, masks, cpl, starts, polish=True)
    x = np.asarray(fit.parameters, dtype=float)
    old_step = min(1.0 / np.sqrt(abs(fit.hessian[2, 2])), 0.1 * abs(x[2]) + 1e-6)
    assert x[2] - 2 * old_step < -2.0          # the old step crossed -2 here
    with np.errstate(invalid="ignore"):
        error = np.sqrt(np.diag(covariance(fit)))[2]
    assert 0.05 < error < 0.5                  # the profile likelihood gives +0.25 on its one measurable side


def gaps_in(times, monkeypatch):
    monkeypatch.setattr(L, "tte_path", lambda *args: "fake")
    monkeypatch.setattr(L.GbmTte, "open", staticmethod(lambda path: SimpleNamespace(data=SimpleNamespace(times=times),
                                                                                       close=lambda: None)))
    return L.data_gaps(None, None, None, (0.0, 4.0))


def test_a_long_gap_is_found(monkeypatch):
    rng = np.random.default_rng(11)
    t = np.sort(rng.uniform(0.0, 4.0, 2400))                           # 600 counts/s
    t = np.sort(np.append(t[(t < 2.000) | (t > 2.0535)], 2.0004))      # then nothing from 0.4 ms into a bin for 53 ms
    starts, lengths = gaps_in(t, monkeypatch)
    assert any(abs(s - 2.0004) < 1e-9 and 0.05 < g < 0.06 for s, g in zip(starts, lengths))


def test_short_gaps_are_scored_as_before(monkeypatch):
    rng = np.random.default_rng(5)
    t = np.sort(rng.uniform(0.0, 4.0, 40000))                          # 10 kcps, with three 2.5-3.5 ms holes (r dt 25-35)
    for a, b in ((0.5003, 0.5028), (1.7, 1.703), (3.1155, 3.119)):
        t = t[(t < a) | (t > b)]
    edges = L.aligned_bin_edges((0.0, 4.0), 0.016)
    rate = np.histogram(t, bins=edges)[0] / 0.016
    i = np.clip(np.digitize(t[:-1], edges) - 1, 0, len(rate) - 1)
    as_before = np.maximum(rate[i], rate[np.clip(i + 1, 0, len(rate) - 1)]) * np.diff(t) > 20.0
    starts, lengths = gaps_in(t, monkeypatch)
    assert len(starts) == 3 and np.array_equal(starts, t[:-1][as_before])


def test_a_nan_first_fit_is_replaced():
    class Fitter:
        made = 0

        def __init__(self, *args, **kwargs):
            pass

        def fit(self, function, options=None):
            Fitter.made += 1
            self.statistic = np.nan if Fitter.made == 1 else 10.0 + Fitter.made
            self.parameters = np.asarray(function.default_values)[np.array(function.free)]

    band = Band()
    starts = [[1.0, 100.0, -1.0, -2.5, 100.0], [1.0, 200.0, -1.0, -2.5, 100.0], [1.0, 300.0, -1.0, -2.5, 100.0]]
    best = fit_model(None, None, None, None, band, starts, statistic=Fitter)
    assert best.statistic == 12.0 and band.default_values[1] == 200.0
