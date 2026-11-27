"""
The two-break model's E_peak (spectral_fit_tools.lowbreak_peak, BandLowBreakPeak, peak_search). Run from ignacio/ with:
python -m pytest tests/test_lowbreak_peak.py -q

BandLowBreak's Epeak parameter is the peak of its Band part. With the break's smoothness s = 2 the break still bends the spectrum at
that energy, so the whole model's nuFnu peak can lie 30% away from it (GRB 211211A's 27-66 s: 57 keV against 75). The quoted E_peak is
the whole model's peak, and its error is searched on a form of the model whose parameter is that peak. These tests check the peak
against a fine grid, that the form is the same spectrum, the cases where it can't be used, and (slow) the error search on a fit.
"""
import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gdt.core.spectra.functions import Band, Comptonized

from settings import BURST_ID, CODE_DIR, FIT_RANGE_BGO, FIT_RANGE_NAI, SPECTRAL_DETECTORS
from spectral_fit_tools import (BandLowBreak, BandLowBreakPeak, channel_mask, cstat, fit_model, load_spectra, lowbreak_from_peak,
                                lowbreak_peak, peak_search, profile_error, simulate_pha)

GRID = np.geomspace(0.1, 1e6, 3_000_001)
CASES = {      # A, Eb, alpha1, alpha2, Epeak, beta, s, Epiv
    "GRB 211211A 27-66 s": [1.0, 14.0, -0.07, -1.81, 57.33, -2.29, 2.0, 100.0],
    "GRB 181119A main emission": [1.0, 14.799, -0.126, -1.544, 53.994, -4.366, 2.0, 100.0],
    "break far below the peak": [1.0, 30.0, -0.7, -1.4, 1500.0, -3.0, 2.0, 100.0],
    "nuFnu almost flat (alpha2 -1.99)": [1.0, 516.5, 1.998, -1.99, 2642.1, -9.999, 2.0, 100.0],
    "softer below the break": [1.0, 60.0, -1.1, -0.5, 650.0, -2.8, 2.0, 100.0],
    "alpha2 at its +2 limit": [1.0, 40.0, -0.74, 2.0, 202.7, -3.0, 2.0, 100.0],
    "beta close to -2": [1.0, 25.0, -0.2, -1.6, 90.0, -2.05, 2.0, 100.0],
}


def grid_peak(params):
    return GRID[np.argmax(GRID**2 * BandLowBreak().eval(params, GRID))]


@pytest.mark.parametrize("name", CASES)
def test_the_peak_is_where_nufnu_peaks(name):
    params = CASES[name]
    assert lowbreak_peak(params) == pytest.approx(grid_peak(params), rel=1e-5)


def test_the_parameter_is_the_peak_without_a_break():
    for params in ([1.0, 30.0, -1.2, -1.2, 300.0, -2.5, 2.0, 100.0], [1.0, 1.0, -0.4, -1.3, 800.0, -2.5, 2.0, 100.0]):
        assert lowbreak_peak(params) == pytest.approx(params[4], rel=1e-5)


@pytest.mark.parametrize("name", [n for n in CASES if lowbreak_from_peak(CASES[n][:4] + [lowbreak_peak(CASES[n])] + CASES[n][5:])])
def test_the_peak_form_is_the_same_spectrum(name):
    params = CASES[name]
    form = params[:4] + [lowbreak_peak(params)] + params[5:]
    energies = np.geomspace(1.0, 4e4, 3001)
    assert lowbreak_from_peak(form)[4] == pytest.approx(params[4], rel=1e-12)
    assert np.allclose(BandLowBreakPeak().eval(form, energies), BandLowBreak().eval(params, energies), rtol=1e-12, atol=0.0)
    assert grid_peak(lowbreak_from_peak(form)) == pytest.approx(form[4], rel=1e-5)


def test_peak_search_gives_the_peak_form_or_a_scaled_parameter():
    lb = BandLowBreak()
    lb.default_values = list(CASES["GRB 211211A 27-66 s"])
    form, scale = peak_search(lb)
    assert type(form) is BandLowBreakPeak and scale == 1.0
    assert form.default_values[4] == pytest.approx(75.0, abs=0.05)
    assert form.free == lb.free
    lb.default_values = list(CASES["alpha2 at its +2 limit"])
    same, scale = peak_search(lb)
    assert same is lb and scale * lb.default_values[4] == pytest.approx(lowbreak_peak(lb.default_values), rel=1e-12)
    for other in (Band(), Comptonized(), BandLowBreakPeak()):
        assert peak_search(other) == (other, 1.0)


def test_outside_its_range_the_peak_form_is_too_bright_to_fit():
    energies = np.geomspace(10.0, 1000.0, 5)
    assert np.all(BandLowBreakPeak().eval([1.0, 60.0, -1.1, -0.5, 650.0, -2.8, 2.0, 100.0], energies) >= 1e29)


@pytest.mark.slow
def test_the_error_search_on_the_peak():
    """A fake two-break spectrum through GRB 230307A's precursor responses: refitted in the peak form from the same best fit, C is no
    worse (it can be better: a fit from one start needn't have reached the minimum, and this one was 0.4 short), and the
    profile-likelihood search on the peak gives a finite error on each side. That the two forms are the same spectrum is tested above."""
    phas, baks, rsps = load_spectra(CODE_DIR / "spectra", BURST_ID, SPECTRAL_DETECTORS)
    masks = [channel_mask(r, FIT_RANGE_BGO if d.startswith("b") else FIT_RANGE_NAI) for r, d in zip(rsps, SPECTRAL_DETECTORS)]
    truth = [0.3, 25.0, -0.3, -1.8, 120.0, -2.6, 2.0, 100.0]
    rng = np.random.default_rng(3)
    fake = [simulate_pha(p, b, r, BandLowBreak(), truth, rng) for p, b, r in zip(phas, baks, rsps)]
    lb = BandLowBreak()
    fit = fit_model(fake, baks, rsps, masks, lb, [truth], polish=True)
    form, scale = peak_search(lb)
    assert type(form) is BandLowBreakPeak and scale == 1.0
    assert form.default_values[4] > lb.default_values[4]
    check = copy.deepcopy(form)
    assert cstat(fit_model(fake, baks, rsps, masks, check, [list(form.default_values)])) <= cstat(fit) + 1e-3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = profile_error(fake, baks, rsps, masks, form, fit, 4)
    assert np.isfinite(lo) and np.isfinite(hi) and lo > 0 and hi > 0
