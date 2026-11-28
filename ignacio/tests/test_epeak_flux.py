"""epeak_flux: the line fit with an intrinsic scatter, and how far a point sits from that line."""
import numpy as np

from epeak_flux import line_fit, log_error, offset


def test_log_error_is_half_the_68_percent_range_in_log():
    assert np.isclose(log_error(100.0, 10.0, 10.0), 0.5 * (np.log10(110.0) - np.log10(90.0)))


def test_line_fit_gives_back_the_slope_and_scatter_it_was_made_with():
    rng = np.random.default_rng(1)
    x = rng.uniform(-6.0, -4.0, 400)
    sy = np.full(x.size, 0.02)
    y = 1.0 + 0.5 * x + rng.normal(0.0, 0.1, x.size) + rng.normal(0.0, sy)
    a, b, s, cov = line_fit(x, y, sy)
    assert abs(b - 0.5) < 3 * np.sqrt(cov[1, 1])
    assert abs(s - 0.1) < 0.015


def test_an_exact_line_has_no_scatter():
    x = np.linspace(0.0, 1.0, 10)
    a, b, s, _ = line_fit(x, 2.0 - x, np.full(10, 0.01))
    assert np.isclose(a, 2.0, atol=1e-6) and np.isclose(b, -1.0, atol=1e-6) and s < 1e-3


def test_offset_of_a_point_below_the_line_and_its_error():
    x = np.linspace(0.0, 1.0, 10)
    y, sy = 2.0 - x, np.full(10, 0.01)
    r = offset(x, y, sy, 0.5, 1.5 - 0.3, 0.02, extra=0.05)
    assert np.isclose(r["offset"], -0.3, atol=1e-4) and r["inside"]
    assert np.isclose(r["err"], np.sqrt(0.02 ** 2 + r["line_err"] ** 2 + r["scatter"] ** 2 + 0.05 ** 2))
    assert not offset(x, y, sy, 2.0, 0.0, 0.02)["inside"]
