"""
spectral_fit_tools.settle_lowbreak: a two-break fit that stopped partway down the valley near alpha2 = -2, or was pulled onto alpha2's
limit, is taken to the bottom of the valley, wherever along it that is, and one away from the valley is left where it is. Run from
ignacio/ with:  python -m pytest tests/test_settle_lowbreak.py -q

Near alpha2 = -2 BandLowBreak's Epeak parameter, (2 + alpha2) E0, and alpha2 trade off along a narrow valley in which E0 hardly moves,
and the minimisers can't follow it (GRB 211211A's 27-66 s, notebook 14). These fits use fake spectra made through GRB 230307A's
precursor responses: two with a flat nuFnu above a 20 keV break, one whose held-alpha2 profile falls all the way to the limit and one
whose profile has its bottom inside the valley, and two clean breaks, at alpha2 -0.7 and -1.4.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import BURST_ID, CODE_DIR, FIT_RANGE_BGO, FIT_RANGE_NAI, SPECTRAL_DETECTORS
from spectral_fit_tools import (BandLowBreak, SETTLE_ALPHA2, SETTLE_BELOW, channel_mask, cstat, fit_model, load_spectra, settle_lowbreak,
                                simulate_pha)

START = [None, 15.0, -0.2, -1.8, 80.0, -2.6, 2.0, 100.0]           # alpha2 -1.8 with E0 400 keV; the amplitude is the truth's


def fake(truth, seed):
    phas, baks, rsps = load_spectra(CODE_DIR / "spectra", BURST_ID, SPECTRAL_DETECTORS)
    masks = [channel_mask(r, FIT_RANGE_BGO if d.startswith("b") else FIT_RANGE_NAI) for r, d in zip(rsps, SPECTRAL_DETECTORS)]
    rng = np.random.default_rng(seed)
    return [simulate_pha(p, b, r, BandLowBreak(), truth, rng) for p, b, r in zip(phas, baks, rsps)], baks, rsps, masks


def held_at(data, values, alpha2):
    """The model fitted with alpha2 held at this value from these values, E0 kept. Returns C and the values."""
    held = BandLowBreak()
    held.free = list(held.free)
    held.free[3] = False
    start = list(values)
    start[4] = (2.0 + alpha2) * values[4] / (2.0 + values[3])
    start[3] = alpha2
    return cstat(fit_model(*data, held, [start], polish=True)), list(held.default_values)


def plain_fit(data, truth):
    lb = BandLowBreak()
    fit = fit_model(*data, lb, [[truth[0]] + START[1:]], polish=True)
    return lb, fit


@pytest.mark.slow
def test_a_fit_partway_down_the_valley_goes_on_to_the_limit():
    """Bright flat nuFnu above the break, alpha2 at its limit, and this realisation's profile falls all the way to it: started at alpha2
    -1.8 the fit stops far above the minimum. Settled, C is no higher than the plain fit's or the held fit's at the limit, alpha2 ends at
    the limit, and every parameter is free and in default_values."""
    truth = [10.0, 20.0, -0.4, -1.99, 4.0, -2.6, 2.0, 100.0]         # E0 = 400 keV
    data = fake(truth, 11)
    with warnings.catch_warnings(action="ignore"):
        lb, fit = plain_fit(data, truth)
        before, values = cstat(fit), list(lb.default_values)
        at_limit, _ = held_at(data, values, lb.min_values[3])
        new, moved = settle_lowbreak(*data, lb, fit)
    assert cstat(new) <= min(before, at_limit) + 1e-6
    assert len(new.parameters) == sum(lb.free) and len(lb.default_values) == 8
    assert lb.default_values[3] < lb.min_values[3] + 1e-3
    assert moved == (cstat(new) < before - 1e-6)


@pytest.mark.slow
def test_a_minimum_inside_the_valley_is_found_and_not_pulled_onto_the_limit():
    """Truth alpha2 -1.96, but this realisation's profile has its bottom near -1.8, about 1.4 below the limit's, and between two of
    SETTLE_ALPHA2. From a fit that stopped partway (alpha2 -1.65) and from one held at the limit and freed there (where GDT's gradient
    keeps it), the settled fit is at that bottom: lower than the held fit at every one of SETTLE_ALPHA2 and than the held fits 0.005
    either side of it, well below the limit, with alpha2 off it, so the break can count as clean."""
    truth = [3.0, 20.0, -0.4, -1.96, 16.0, -2.6, 2.0, 100.0]          # E0 = 400 keV
    data = fake(truth, 5)
    with warnings.catch_warnings(action="ignore"):
        lb, fit = plain_fit(data, truth)
        before, values = cstat(fit), list(lb.default_values)
        profile = [held_at(data, values, a)[0] for a in SETTLE_ALPHA2]
        new, moved = settle_lowbreak(*data, lb, fit)
        settled = list(lb.default_values)
        either_side = [held_at(data, settled, settled[3] + d)[0] for d in (-0.005, 0.005)]
        # the same spectrum from a fit on the limit: held there, then freed with GDT's own gradient, which can't take it off
        trapped = BandLowBreak()
        _, limit_values = held_at(data, values, trapped.min_values[3])
        stuck = fit_model(*data, trapped, [limit_values], method="L-BFGS-B", polish=True)
        from_limit, moved_from_limit = settle_lowbreak(*data, trapped, stuck)
    assert moved and cstat(new) < min(profile) - 0.01 and cstat(new) <= min(either_side) + 1e-6
    assert cstat(new) < profile[0] - 1.0                              # profile[0] is the limit, -1.99
    assert settled[3] > -1.95
    assert moved_from_limit and cstat(from_limit) <= cstat(new) + 1e-3 and trapped.default_values[3] > -1.95


@pytest.mark.slow
def test_a_fit_away_from_the_valley_is_left_where_it_is():
    """A clean break with alpha2 above SETTLE_BELOW isn't refitted at all, and a clean break at alpha2 -1.4, which the scan does go
    through, comes back exactly as it was because nothing along alpha2 is lower."""
    for truth, seed, scanned in (([0.3, 30.0, -0.4, -0.7, 300.0, -2.8, 2.0, 100.0], 7, False),
                                 ([0.3, 30.0, -0.6, -1.4, 300.0, -2.8, 2.0, 100.0], 7, True)):
        data = fake(truth, seed)
        lb = BandLowBreak()
        with warnings.catch_warnings(action="ignore"):
            fit = fit_model(*data, lb, [truth], polish=True)
            values = list(lb.default_values)
            new, moved = settle_lowbreak(*data, lb, fit)
        assert (values[3] < SETTLE_BELOW) == scanned
        assert not moved and new is fit and lb.default_values == values
