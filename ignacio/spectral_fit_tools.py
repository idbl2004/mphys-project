"""
Spectral-fit helpers for the GBM spectra in notebooks 08-15.

Fits use SpectralFitterPstat: Poisson data with the polynomial background held
fixed. GDT's own Hessian gives errors 3-8x too small for these fits (notebook 11),
so the covariance is recomputed here with central differences.
"""
import copy
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from gdt.core.pha import Pha, Bak
from gdt.core.data_primitives import EnergyBins
from gdt.core.binning.unbinned import bin_by_edges
from gdt.core.background.primitives import BackgroundSpectrum
from gdt.missions.fermi.gbm.tte import GbmTte
from gdt.missions.fermi.gbm.response import GbmRsp, GbmRsp2
from gdt.core.spectra.fitting import SpectralFitterPstat
from gdt.core.spectra.functions import Function

from lightcurve_tools import tte_path, fit_background


class BandLowBreak(Function):
    """Band function with a smooth extra break below the peak.

    N(E) = A (E/Epiv)^alpha2 exp(-E/E0) S(E)  below Ec = (alpha2 - beta) E0, E0 = Epeak / (2 + alpha2),
    and the Band power law with slope beta above Ec, continuous at Ec.
    S(E) = [1 + (Eb/E)^s]^((alpha2 - alpha1)/s) turns the slope from alpha1 below Eb into alpha2 above it;
    s sets the sharpness of the break (fixed). With Eb -> 0 or alpha1 = alpha2 it is the Band function.
    """
    nparams = 8
    param_list = [("A", "ph/s/cm^2/keV", "Amplitude"), ("Eb", "keV", "Low-energy break"),
                  ("alpha1", "", "Index below the break"), ("alpha2", "", "Index between break and peak"),
                  ("Epeak", "keV", "SED peak"), ("beta", "", "High-energy index"),
                  ("s", "", "Break sharpness"), ("Epiv", "keV", "Pivot energy")]
    default_values = [0.01, 50.0, -0.67, -1.5, 500.0, -3.0, 2.0, 100.0]
    delta_abs = [0.1] * 8
    delta_rel = [0.01] * 8
    min_values = [1e-10, 1.0, -1.9, -1.99, 1.0, -10.0, 0.5, 0.01]
    max_values = [np.inf, 5000.0, 2.0, 2.0, np.inf, -2.0001, 10.0, np.inf]
    free = [True, True, True, True, True, True, False, False]

    def eval(self, params, x):
        A, Eb, alpha1, alpha2, Epeak, beta, s, Epiv = params
        x = np.asarray(x, dtype=float)
        e0 = Epeak / (2.0 + alpha2)
        ec = (alpha2 - beta) * e0

        def shape(e):
            return (1.0 + (Eb / e) ** s) ** ((alpha2 - alpha1) / s)

        out = np.empty_like(x)
        low = x < ec
        out[low] = A * (x[low] / Epiv) ** alpha2 * np.exp(-x[low] / e0) * shape(x[low])
        out[~low] = (A * (ec / Epiv) ** alpha2 * np.exp(beta - alpha2) * shape(ec)
                     * (x[~low] / ec) ** beta)
        return out


def make_spectra(data_dir, burst_id, det, windows, bkg_windows, order):
    """Source PHA and background spectrum of one detector for each window.

    windows is {label: (t_start, t_stop)}. The background polynomial is fitted
    once and integrated over every window. Returns ({label: (pha, bkg)},
    background reduced chi2).
    """
    fitter, reduced_chi2 = fit_background(data_dir, burst_id, det, bkg_windows, order)
    tte = GbmTte.open(tte_path(data_dir, burst_id, det))
    spectra = {}
    for label, window in windows.items():
        # one bin with exactly these edges, so the exposure is the live time of the window
        pha = tte.to_phaii(bin_by_edges, np.array(window)).to_pha(time_ranges=[window])
        model = fitter.interpolate_bins(np.array([window[0]]), np.array([window[1]]))
        # GDT's own integrate_time would use the exposure of the 1.024 s fit bins,
        # so the background rate is multiplied by the source live time instead
        bkg = BackgroundSpectrum(np.ravel(model.rates), np.ravel(model.rate_uncertainty),
                                 pha.data.lo_edges, pha.data.hi_edges,
                                 np.full(pha.num_chans, pha.exposure))
        spectra[label] = (pha, bkg)
    tte.close()
    return spectra, reduced_chi2


def make_spectrum(data_dir, burst_id, det, window, bkg_windows, order):
    """Source PHA, background spectrum and background reduced chi2 for one window."""
    spectra, reduced_chi2 = make_spectra(data_dir, burst_id, det, {"window": window}, bkg_windows, order)
    pha, bkg = spectra["window"]
    return pha, bkg, reduced_chi2


def rsp2_path(data_dir, burst_id, det):
    """Newest CSPEC response file (.rsp2) for one detector."""
    return sorted(Path(data_dir).glob(f"glg_cspec_{det}_{burst_id}_v*.rsp2"))[-1]


def write_rsp(rsp, directory, filename):
    """Write a single-DRM response so that it reads back exactly.

    GDT 2.2.3 writes the full matrix but keeps the F_CHAN/N_CHAN row packing of
    the file the DRM came from, so rows packed differently there are read back
    shifted. Declaring one group per row, covering every channel, fixes that.
    """
    n_rows = rsp.num_ebins
    rsp._ngrp = np.ones(n_rows, dtype=np.int16)
    rsp._fchan = [np.array([1], dtype=np.int16)] * n_rows
    rsp._nchan = [np.array([rsp.num_chans], dtype=np.int16)] * n_rows
    rsp.write(directory, filename=filename, overwrite=True)


def window_response(data_dir, burst_id, det, window, bin_width=0.256):
    """Response for a time window, and how it was made.

    The .rsp2 file has one DRM every ~40 s. If the window sits inside one of
    them, that DRM is used. If it crosses a boundary, each 0.256 s bin of the
    window takes its nearest DRM, weighted by the counts in the bin (GDT's
    Rsp2.weighted, which GDT suggests for long accumulations).
    """
    rsp2 = GbmRsp2.open(rsp2_path(data_dir, burst_id, det))
    covers = np.flatnonzero((np.asarray(rsp2.tstart) <= window[0]) & (np.asarray(rsp2.tstop) >= window[1]))
    if covers.size:
        rsp, how = rsp2.extract_drm(index=covers[0]), "single DRM"
    else:
        edges = response_bin_edges(window, bin_width)
        tte = GbmTte.open(tte_path(data_dir, burst_id, det))
        lightcurve = tte.to_phaii(bin_by_edges, edges).to_lightcurve()
        tte.close()
        rsp, how = rsp2.weighted(lightcurve), "counts-weighted"
    rsp2.close()
    return rsp, how


def load_spectra(spectrum_dir, burst_id, detectors, label="precursor"):
    """PHA, BAK and RSP files written by notebook 08."""
    stems = [spectrum_dir / f"{burst_id}_{det}_{label}" for det in detectors]
    return ([Pha.open(f"{s}.pha") for s in stems],
            [Bak.open(f"{s}.bak") for s in stems],
            [GbmRsp.open(f"{s}.rsp") for s in stems])


def channel_mask(rsp, energy_range):
    """Channels overlapping energy_range, without channel 0 and the overflow channel."""
    lo = np.asarray(rsp.ebounds.low_edges())
    hi = np.asarray(rsp.ebounds.high_edges())
    mask = (hi > energy_range[0]) & (lo < energy_range[1])
    mask[0] = mask[-1] = False
    return mask


def cstat(fitter):
    """C-stat as RMfit/XSPEC quote it; GDT stores -ln L."""
    return 2.0 * fitter.statistic


def fit_model(phas, baks, rsps, masks, function, starts,
              statistic=SpectralFitterPstat, method="SLSQP", polish=False):
    """Best of several fits started from `starts` (full parameter vectors).

    With polish=True the best fit is restarted with L-BFGS-B and kept if that
    lowers the C-stat: SLSQP can report success after a few steps when the
    gradient at the start is very large. The best-fit values are left in
    function.default_values.
    """
    free = np.array(function.free)
    best = None
    for start in starts:
        fitter = statistic(phas, baks, rsps, channel_masks=masks, method=method)
        function.default_values = list(start)
        with warnings.catch_warnings(action="ignore"):
            fitter.fit(function, options={"maxiter": 2000})
        if best is None or fitter.statistic < best.statistic or np.isnan(best.statistic):
            best, best_full = fitter, np.array(start, dtype=float)
    best_full[free] = best.parameters

    if polish:
        fitter = statistic(phas, baks, rsps, channel_masks=masks, method="L-BFGS-B")
        function.default_values = list(best_full)
        with warnings.catch_warnings(action="ignore"):
            fitter.fit(function, options={"maxiter": 5000})
        if fitter.statistic < best.statistic or np.isnan(best.statistic):
            best = fitter
            best_full[free] = best.parameters
    function.default_values = list(best_full)
    return best


def scaled_starts(function, phas, baks, rsps, masks, shapes):
    """Starting vectors whose amplitude (first parameter) reproduces the observed net counts.

    shapes are full parameter vectors; only their amplitude is replaced.
    Starting from the right normalisation keeps the minimiser away from the
    huge gradients a wrong amplitude gives.
    """
    net, starts = 0.0, []
    for pha, bak, mask in zip(phas, baks, masks):
        bkg_counts = bak.data.counts if isinstance(bak, Bak) else bak.counts
        net += np.sum((np.asarray(pha.data.counts) - np.asarray(bkg_counts))[mask])
    for shape in shapes:
        unit = [1.0] + list(shape[1:])
        model = sum(np.sum(np.asarray(rsp.drm.fold_spectrum(function.eval, unit))[mask]) * pha.exposure
                    for pha, rsp, mask in zip(phas, rsps, masks))
        starts.append([max(net, 1.0) / model] + list(shape[1:]))
    return starts


def covariance(fitter, step=1.0):
    """Covariance of the free parameters from a central-difference Hessian of -2 ln L.

    Steps are `step` times each parameter's conditional error (the diagonal of
    GDT's Hessian, which is fine); the result is stable for steps of 0.3-1.
    A step is capped at 10% of the parameter's value, so a parameter the data
    barely constrain (beta in faint windows) isn't stepped out of its range.
    """
    x = np.asarray(fitter.parameters, dtype=float)
    h = covariance_steps(fitter, step)

    def m2lnl(params):
        return -2.0 * fitter._fold_model(fitter._function.fit_eval, params)

    n = x.size
    hess = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            corners = []
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                y = x.copy()
                y[i] += si * h[i]
                y[j] += sj * h[j]
                corners.append(m2lnl(y))
            hess[i, j] = hess[j, i] = (corners[0] - corners[1] - corners[2] + corners[3]) / (4 * h[i] * h[j])
    return np.linalg.inv(hess / 2.0)     # Fisher matrix = Hessian of -ln L


PROFILE_TOLERANCE = 0.05     # how far above the best fit's C the refit at the best value may come back before the refits count as stopping short


def profile_error(phas, baks, rsps, masks, function, fitter, index, reach=10.0, delta=1.0,
                  extra_starts=()):
    """(-, +) profile-likelihood error on free parameter `index`, others refitted.

    delta = 1 gives the 68% interval; delta = 2.71 gives a one-sided 95% limit.
    A side that doesn't reach delta within `reach` sigma (or the parameter
    bound) comes back as NaN: the data don't constrain it. Each refit starts
    from the best fit and from extra_starts (full vectors), so it can't stall
    in a local minimum that the full fit avoided.

    The refits are plain fits, without the polish the best fit had. On a hard
    fit (the two-break model on a long, bright window) they can stop short of
    the minimum, and the search then fails or stops on a jump. So the refit at
    the best value itself comes first. If it comes back more than
    PROFILE_TOLERANCE above the best fit's C, if the search fails, or if a side
    finds nothing while the covariance's sigma is under 2% of the value, the
    search is made again with every refit polished, from a sigma of at least 2%
    of the value. A fit whose plain refits reach the minimum gets exactly what
    it got before.
    """
    best = list(function.default_values)
    k = np.flatnonzero(function.free)[index]
    with np.errstate(invalid="ignore"):
        sigma = np.sqrt(covariance(fitter)[index, index])
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 0.1 * abs(best[k]) + 0.1          # covariance unusable here: search on a fixed scale
    c_min = cstat(fitter)
    starts = [list(best)] + [list(s) for s in extra_starts]

    def refit(value, polish):
        trial = copy.deepcopy(function)
        trial.free = [f and i != k for i, f in enumerate(function.free)]
        held = [list(s) for s in starts]
        for s in held:
            s[k] = value
        return cstat(fit_model(phas, baks, rsps, masks, trial, held, polish=polish))

    def search(polish, scale, c_ref):
        def delta_c(value):
            c = refit(value, polish)
            if c < c_ref - 0.01:
                warnings.warn(f"profiling found a fit {c_ref - c:.2f} better than the best fit")
            return c - c_ref - delta

        errors = []
        for sign, bound in ((-1, function.min_values[k]), (1, function.max_values[k])):
            edge = best[k] + sign * reach * scale
            edge = max(edge, bound) if sign < 0 else min(edge, bound)
            if delta_c(edge) < 0:
                errors.append(np.nan)                    # not constrained within `reach` sigma
            else:
                root = brentq(delta_c, best[k], edge, xtol=1e-3 * scale)
                errors.append(abs(root - best[k]))
        return tuple(errors)

    floor = 0.02 * abs(best[k])
    if refit(best[k], False) - c_min <= PROFILE_TOLERANCE:
        try:
            errors = search(False, sigma, c_min)
            if sigma >= floor or not np.isnan(errors).any():
                return errors
        except (ValueError, RuntimeError):            # no change of sign: a refit stopped short
            pass
    c_ref = min(c_min, refit(best[k], True))
    return search(True, max(sigma, floor), c_ref)


def energy_flux(function, params, erange=(10.0, 1000.0)):
    """Energy flux in erg/cm2/s (GDT converts keV to erg)."""
    return function.integrate(params, erange, energy=True)


def flux_with_error(function, fitter, erange=(10.0, 1000.0), num_samples=2000, seed=1):
    """Flux and its error, propagated by sampling the parameters from covariance()."""
    rng = np.random.default_rng(seed)
    best = np.asarray(fitter.parameters, dtype=float)
    samples = rng.multivariate_normal(best, covariance(fitter), size=num_samples)
    free = np.array(function.free)
    inside = np.all((samples > np.array(function.min_values)[free])
                    & (samples < np.array(function.max_values)[free]), axis=1)
    fluxes = [energy_flux(function, s, erange) for s in samples[inside]]
    return energy_flux(function, best, erange), np.std(fluxes)


def simulate_pha(pha, bak, rsp, function, params, rng):
    """Poisson realisation of model (full parameter vector) + background, for checks only."""
    expected = np.asarray(rsp.drm.fold_spectrum(function.eval, params)) * pha.exposure \
        + np.asarray(bak.data.counts)
    fake = EnergyBins(rng.poisson(expected), pha.data.lo_edges, pha.data.hi_edges, pha.exposure)
    return Pha.from_data(fake, gti=pha.gti, trigger_time=pha.trigtime)


def response_bin_edges(window, bin_width=0.256):
    """Edges of the bins a window is cut into for its counts-weighted response: one every bin_width from the start, then the end.

    When the window is a whole number of bins, np.arange can give the end itself as the last start (to within rounding), and the
    end would then appear twice, which stops GDT's histogram. So a start within a microsecond of the end is dropped. The TTE clock
    ticks every 2 microseconds, so no real bin is lost, and every other window gets the edges it always had.
    """
    starts = np.arange(window[0], window[1], bin_width)
    return np.append(starts[starts < window[1] - 1e-6], window[1])


def covariance_steps(fitter, step=1.0):
    """The steps covariance() takes: `step` times each parameter's conditional error, capped at 10% of its value.

    The diagonal of the Hessian is evaluated two steps from the best fit. For a soft Comptonized (index near -2) that point can lie
    below -2, where the model grows as exp(+E/E0) out to 40 MeV and -2 ln L explodes, so the index's error came out as zero, with no
    sign that anything had gone wrong. Where a point two steps away is more than 1000 above the best fit's -2 ln L, that parameter's
    step is halved until it isn't. An ordinary fit's points two steps away are about 4 above, so its steps are what they always were.
    (A point where the model isn't defined gives NaN, as Band's beta below -2 does, and is left alone: the NaN error shows.)
    """
    x = np.asarray(fitter.parameters, dtype=float)
    h = np.minimum(step / np.sqrt(np.abs(np.diag(fitter.hessian))), 0.1 * np.abs(x) + 1e-6)

    def m2lnl(params):
        return -2.0 * fitter._fold_model(fitter._function.fit_eval, params)

    base = m2lnl(x)
    for i in range(x.size):
        for _ in range(30):
            far = []
            for sign in (1.0, -1.0):
                y = x.copy()
                y[i] += 2.0 * sign * h[i]
                far.append(m2lnl(y))
            if not any(np.isfinite(f) and f - base > 1e3 for f in far):
                break
            h[i] /= 2.0
    return h


def lowbreak_peak(params):
    """The nuFnu peak of the whole BandLowBreak model, for a full parameter vector.

    BandLowBreak's Epeak is the peak of the Band part, (2 + alpha2) E0. The break still bends the spectrum there: the log-slope of
    nuFnu is 2 + alpha2 - E/E0 + (alpha1 - alpha2) x/(1 + x), with x = (Eb/E)^s, and at Epeak that is (alpha1 - alpha2) x/(1 + x), not
    zero. With a sharp break far below the peak the difference is negligible, but with s = 2 and Eb within about 5 times Epeak it can
    be 30%. When alpha1 >= alpha2 the slope falls with E, so the peak is its one root between Epeak and Ec (or Ec, if nuFnu is still
    rising there). Otherwise the slope can turn more than once, so the peak is the highest point of a fine grid below Ec, refined to
    the root next to it. Above Ec nuFnu falls (beta < -2), so the peak is never beyond it.
    """
    A, Eb, alpha1, alpha2, Epeak, beta, s, Epiv = params
    e0 = Epeak / (2.0 + alpha2)
    ec = (alpha2 - beta) * e0

    def slope(e):
        x = (Eb / e) ** s
        return 2.0 + alpha2 - e / e0 + (alpha1 - alpha2) * x / (1.0 + x)

    if alpha1 >= alpha2:
        if slope(ec) >= 0.0:
            return float(ec)
        return float(brentq(slope, Epeak, ec, xtol=1e-12 * Epeak, rtol=1e-14)) if slope(Epeak) > 0.0 else float(Epeak)
    grid = np.geomspace(1e-3 * min(Eb, Epeak), ec, 20001)
    k = int(np.argmax(grid**2 * BandLowBreak().eval(list(params), grid)))
    if 0 < k < grid.size - 1 and slope(grid[k - 1]) > 0.0 > slope(grid[k + 1]):
        return float(brentq(slope, grid[k - 1], grid[k + 1], xtol=1e-12 * grid[k], rtol=1e-14))
    return float(grid[k])


def lowbreak_from_peak(params):
    """BandLowBreakPeak's parameters (Epeak the whole model's peak) as BandLowBreak's, or None where no BandLowBreak peaks there.

    The slope in lowbreak_peak is zero at Epeak when E0 = Epeak / [2 + alpha2 + (alpha1 - alpha2) x/(1 + x)], x = (Eb/Epeak)^s. That is
    the model's only maximum when alpha1 >= alpha2, and it is on the Band part when the peak is below Ec = (alpha2 - beta) E0.
    """
    A, Eb, alpha1, alpha2, Epeak, beta, s, Epiv = params
    if alpha1 < alpha2:
        return None
    x = (Eb / Epeak) ** s
    bracket = 2.0 + alpha2 + (alpha1 - alpha2) * x / (1.0 + x)
    if not 0.0 < bracket < alpha2 - beta:
        return None
    return [A, Eb, alpha1, alpha2, (2.0 + alpha2) * Epeak / bracket, beta, s, Epiv]


class BandLowBreakPeak(BandLowBreak):
    """BandLowBreak with Epeak the nuFnu peak of the whole model (lowbreak_peak), so that profile_error searches the peak itself.

    The same spectra as BandLowBreak wherever lowbreak_from_peak has an answer; elsewhere the model is made enormous, so a fit
    can't go there.
    """
    param_list = BandLowBreak.param_list[:4] + [("Epeak", "keV", "nuFnu peak of the whole model")] + BandLowBreak.param_list[5:]

    def eval(self, params, x):
        lowbreak = lowbreak_from_peak(params)
        if lowbreak is None:
            return np.full(np.shape(x), 1e30)
        return BandLowBreak.eval(self, lowbreak, x)


def peak_search(function):
    """The model whose E_peak error to search, and the factor that turns its parameter into the quoted E_peak, for a fitted model.

    For a BandLowBreak, the quoted E_peak is the whole model's nuFnu peak (lowbreak_peak), not its Epeak parameter. Where a
    BandLowBreakPeak gives the same fit, that comes back, at the same best fit, with 1, so the profile-likelihood error is the peak's
    own. Where none does (alpha1 < alpha2, or the peak at Ec), the BandLowBreak itself comes back with peak / Epeak, and the
    parameter's error is scaled by it. Any other model comes back as it is, with 1: its E_peak parameter is its peak. Either way the
    quoted E_peak is the returned model's default_values at E_peak's index times the factor.
    """
    if type(function) is not BandLowBreak:
        return function, 1.0
    best = list(function.default_values)
    peak = lowbreak_peak(best)
    form = BandLowBreakPeak()
    form.default_values = best[:4] + [peak] + best[5:]
    form.free = list(function.free)
    if lowbreak_from_peak(form.default_values) is None:
        return function, peak / best[4]
    return form, 1.0


SETTLE_BELOW = -1.0                                 # a two-break fit with alpha2 below this is also fitted along alpha2 held fixed
SETTLE_ALPHA2 = -2.0 + np.geomspace(0.01, 1.0, 12)  # the values it is held at: -1.99 to -1, closest together near -2
SETTLE_XTOL = 1e-3                                  # how closely the bottom between two of them is then found, in alpha2


def settle_lowbreak(phas, baks, rsps, masks, function, fit):
    """A BandLowBreak fit taken to the bottom of the valley near alpha2 = -2, wherever along it the bottom is.

    Near alpha2 = -2 the Epeak parameter, (2 + alpha2) E0, and alpha2 trade off along a long, narrow valley in which E0, where the spectrum
    cuts off, hardly moves, and the minimisers can't follow it. GDT's gradient steps alpha2 by 1%, which changes 2 + alpha2 by 10-40% there,
    and below -1.98 the step reaches past -2, where the model isn't defined and every channel drops out of the statistic, so C reads 0 and
    the gradient always points at the limit. A fit can stop anywhere along the valley or be pulled onto the limit from a minimum inside it,
    and a fit freed at the limit stays there. The valley is flat enough that a fit can also stop well above it: GRB 090131A's main emission
    stopped at alpha2 -1.48 with the bottom at -1.73, 2.0 lower in C. With alpha2 held fixed the fits behave. So when alpha2 is below
    SETTLE_BELOW, the model is fitted with alpha2 held at each value of SETTLE_ALPHA2, going out from the fit's own alpha2 both ways, each
    held fit started from the one before it and from the fit itself (E0 kept in both). If the lowest of them is lower in C than the fit, the
    bottom of the held fits is then found between its two neighbours (the fit's own alpha2 counts as one) to SETTLE_XTOL in alpha2, by
    Brent's method on the held fits, and the model is freed from there with L-BFGS-B, which only goes downhill. Freeing it seldom moves
    alpha2, for the same reason the fit stopped, so without the search between the values the fit would end on one of them. That matters
    because the valley can be flat enough that whether the break counts as clean changes along it: in GRB 090131A's main emission the held
    fit at -1.72 is only 0.008 above the bottom (at -1.73) in C, and the break counts as clean at the bottom but not there, where the lower
    slope is on its limit. If the freed fit ends lower in C than the fit, it is the best fit; if not, the fit comes back as it was. In GRB
    211211A's 27-66 s the fit from 49 starts stopped at C 813.4 with alpha2 -1.81, and the held fits fall steadily to 805.9 at the limit.
    Returns the fit and whether it moved; function holds the best values afterwards, as after fit_model.
    """
    best = list(function.default_values)
    if not best[3] < SETTLE_BELOW:
        return fit, False

    def held_at(values, alpha2):
        start = list(values)
        start[3] = alpha2
        start[4] = max((2.0 + alpha2) * values[4] / max(2.0 + values[3], 1e-3), 1.01 * function.min_values[4])
        return start

    held = type(function)()
    held.free = list(function.free)
    held.free[3] = False
    scan = []
    towards_limit = sorted((a for a in SETTLE_ALPHA2 if a < best[3] - 1e-9), reverse=True)
    away_from_it = sorted(a for a in SETTLE_ALPHA2 if a > best[3] + 1e-9)
    for path in (towards_limit, away_from_it):
        previous = best
        for alpha2 in path:
            starts = [held_at(previous, alpha2)] + ([held_at(best, alpha2)] if previous is not best else [])
            c = cstat(fit_model(phas, baks, rsps, masks, held, starts, polish=True))
            previous = list(held.default_values)
            if np.isfinite(c):
                scan.append((c, previous))
    if scan and min(c for c, _ in scan) < cstat(fit) - 1e-6:
        profile = sorted(scan + [(cstat(fit), best)], key=lambda s: s[1][3])
        i = min(range(len(profile)), key=lambda j: profile[j][0])
        lo, hi = profile[max(i - 1, 0)][1][3], profile[min(i + 1, len(profile) - 1)][1][3]
        found = [profile[i]]

        def held_c(alpha2):
            nearest = min(profile, key=lambda s: abs(s[1][3] - alpha2))[1]
            starts = [held_at(nearest, alpha2)] + ([held_at(profile[i][1], alpha2)] if nearest is not profile[i][1] else [])
            c = cstat(fit_model(phas, baks, rsps, masks, held, starts, polish=True))
            if not np.isfinite(c):
                return profile[i][0] + 1e3          # a held fit that failed is never the bottom
            found.append((c, list(held.default_values)))
            return c

        minimize_scalar(held_c, bounds=(lo, hi), method="bounded", options={"xatol": SETTLE_XTOL})
        lowest = min(found, key=lambda s: s[0])[1]
        freed = type(function)()
        freed.free = list(function.free)
        new = fit_model(phas, baks, rsps, masks, freed, [lowest], method="L-BFGS-B", polish=True)
        if cstat(new) < cstat(fit) - 1e-6:
            function.default_values = list(freed.default_values)
            return new, True
    function.default_values = best
    return fit, False
