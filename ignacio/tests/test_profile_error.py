"""
The profile-likelihood error (spectral_fit_tools.profile_error). Run from ignacio/ with:
python -m pytest tests/test_profile_error.py -q

The refits with the parameter held fixed are plain fits. When they can't get back to the best fit's C (GRB 090618A's two-break main
emission came back 0.4 above it, and its error search failed), the search is made again with every refit polished. These tests check
that an ordinary fit gets exactly what the plain search always gave, and that refits made to stop short are mended. They use the GRB
230307A precursor spectra, as tests/test_tools.py does.
"""
import copy
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gdt.core.spectra.functions import Band

import spectral_fit_tools as T
from settings import BURST_ID, CODE_DIR, FIT_RANGE_BGO, FIT_RANGE_NAI, SPECTRAL_DETECTORS
from spectral_fit_tools import channel_mask, covariance, cstat, fit_model, load_spectra, profile_error, scaled_starts


@pytest.fixture(scope="module")
def precursor_fit():
    phas, baks, rsps = load_spectra(CODE_DIR / "spectra", BURST_ID, SPECTRAL_DETECTORS)
    masks = [channel_mask(r, FIT_RANGE_BGO if d.startswith("b") else FIT_RANGE_NAI) for r, d in zip(rsps, SPECTRAL_DETECTORS)]
    band = Band()
    fit = fit_model(phas, baks, rsps, masks, band, scaled_starts(band, phas, baks, rsps, masks, [[1.0, 170.0, -0.6, -3.0, 100.0]]),
                    polish=True)
    return (phas, baks, rsps, masks), band, fit


def plain_search(phas, baks, rsps, masks, function, fitter, index, reach=10.0, delta=1.0):
    """profile_error as it was before 26 Nov 2026: plain refits only."""
    best = list(function.default_values)
    k = np.flatnonzero(function.free)[index]
    sigma = np.sqrt(covariance(fitter)[index, index])
    c_min = cstat(fitter)

    def delta_c(value):
        trial = copy.deepcopy(function)
        trial.free = [f and i != k for i, f in enumerate(function.free)]
        start = list(best)
        start[k] = value
        return cstat(fit_model(phas, baks, rsps, masks, trial, [start])) - c_min - delta

    errors = []
    for sign, bound in ((-1, function.min_values[k]), (1, function.max_values[k])):
        edge = best[k] + sign * reach * sigma
        edge = max(edge, bound) if sign < 0 else min(edge, bound)
        errors.append(np.nan if delta_c(edge) < 0 else abs(brentq(delta_c, best[k], edge, xtol=1e-3 * sigma) - best[k]))
    return tuple(errors)


def stopping_short(by):
    """fit_model whose plain fits come back `by` above their C, as refits that stop short of the minimum do; polished ones are right."""
    real = T.fit_model

    def fit(*args, polish=False, **kwargs):
        result = real(*args, polish=polish, **kwargs)
        return result if polish else SimpleNamespace(statistic=result.statistic + by / 2.0, parameters=result.parameters)
    return fit


def test_an_ordinary_fit_gets_what_it_always_got(precursor_fit):
    data, band, fit = precursor_fit
    function = copy.deepcopy(band)
    assert profile_error(*data, function, fit, 1) == pytest.approx(plain_search(*data, function, fit, 1), rel=1e-12)


@pytest.mark.parametrize("by", [0.4, 2.0])
def test_refits_that_stop_short_are_mended(precursor_fit, monkeypatch, by):
    # 0.4: the search would stop on a jump; 2.0: it would find no change of sign and fail, as the batch did for GRB 090618A
    data, band, fit = precursor_fit
    truth = profile_error(*data, copy.deepcopy(band), fit, 1)
    monkeypatch.setattr(T, "fit_model", stopping_short(by))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mended = profile_error(*data, copy.deepcopy(band), fit, 1)
    assert mended == pytest.approx(truth, rel=0.03)
