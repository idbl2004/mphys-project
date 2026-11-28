"""E_peak against flux inside one burst, and where its precursor sits against that relation (notebook 35).

Inside a burst E_peak falls as the flux falls, so a faint precursor could be soft for that reason alone. line_fit fits log E_peak against
log flux through a set of windows by maximum likelihood, with each window's error on log E_peak and an intrinsic scatter about the line;
offset says how far a precursor sits from that line at its own flux. Its error adds in quadrature the precursor's own error, the line's
error at that flux, the scatter and any extra term given (an instrument systematic, say)."""
import numpy as np
from scipy.optimize import minimize


def log_error(ep, err_lo, err_hi):
    """The error on log10 E_peak from E_peak's own lower and upper errors: half the width of the 68% range in log10."""
    ep, err_lo, err_hi = (np.asarray(v, float) for v in (ep, err_lo, err_hi))
    return 0.5 * (np.log10(ep + err_hi) - np.log10(ep - err_lo))


def line_fit(x, y, sy):
    """y = a + b x through points with Gaussian errors sy and an intrinsic scatter s about the line, by maximum likelihood.
    Returns a, b, s and the covariance of (a, b) at that s."""
    x, y, sy = (np.asarray(v, float) for v in (x, y, sy))

    def nll(p):
        a, b, log_s = p
        var = sy ** 2 + np.exp(2 * log_s)
        return 0.5 * np.sum((y - a - b * x) ** 2 / var + np.log(var))

    slope, intercept = np.polyfit(x, y, 1)
    start = [intercept, slope, np.log(max(np.std(y - intercept - slope * x), 1e-3))]
    res = minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 40000})
    a, b, log_s = res.x
    var = sy ** 2 + np.exp(2 * log_s)
    design = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(design.T @ (design / var[:, None]))
    return float(a), float(b), float(np.exp(log_s)), cov


def offset(x, y, sy, xp, yp, syp, extra=0.0):
    """How far the point (xp, yp +- syp) sits from the line through (x, y +- sy), in the units of y, with its error and the line's
    numbers. inside says whether xp lies within the range of x, so that the line is read where it has windows."""
    a, b, s, cov = line_fit(x, y, sy)
    line = a + b * xp
    g = np.array([1.0, xp])
    line_err = float(np.sqrt(g @ cov @ g))
    err = float(np.sqrt(syp ** 2 + line_err ** 2 + s ** 2 + extra ** 2))
    return dict(n=len(x), slope=b, slope_err=float(np.sqrt(cov[1, 1])), scatter=s, line=line, line_err=line_err, offset=yp - line,
                err=err, sigma=(yp - line) / err, inside=bool(np.min(x) <= xp <= np.max(x)))
