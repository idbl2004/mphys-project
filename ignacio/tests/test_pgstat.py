"""
zhu.spectra.safe_pgstat, the PGSTAT of Zhu et al.'s way of fitting. Run from ignacio/ with:
python -m pytest tests/test_pgstat.py -q

PGSTAT puts into each channel the background that maximises the likelihood. GDT's pgstat follows the XSPEC manual's recipe for it, and
in a sparse channel (background variance far above its counts, a model asking for more counts than were seen) that recipe takes the root
that makes the model's total counts negative, so GDT returns NaN. safe_pgstat takes the other root there and is GDT's arithmetic
everywhere else. These tests check it against the likelihood maximised by brute force, channel by channel, check that it is GDT's
value wherever GDT's is finite, and check that nothing jumps where the root changes.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gdt.core.spectra.fitting import pgstat

from zhu.spectra import safe_pgstat


def gdt(*args):
    with warnings.catch_warnings(action="ignore"), np.errstate(all="ignore"):
        return pgstat(*args)


def brute_force(n, m, t, b, v, tb):
    """Minus the smallest value of PGSTAT's sum over the background f of each channel, found numerically (f > -m where n > 0)."""
    total = 0.0
    for ni, mi, bi, vi in zip(n, m, b, v):
        if ni == 0:
            def each(f):
                return t * (mi + f) + (bi - tb * f) ** 2 / (2 * vi)
            grid = np.linspace(-1e5, 1e5, 400_001)
        else:
            def each(f):
                return t * (mi + f) - ni * np.log(t * (mi + f)) + (bi - tb * f) ** 2 / (2 * vi) - ni * (1 - np.log(ni))
            grid = -mi + np.geomspace(1e-12, 1e6, 400_001) * max(1.0, mi)
        with np.errstate(all="ignore"):
            values = each(grid)
        i = int(np.nanargmin(values))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        best = minimize_scalar(each, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-14 * max(1.0, abs(grid[i]))))
        total += min(best.fun, values[i])
    return -total


def one(m, n=5.0, b=8.0, v=625.0, t=10.0, tb=10.0):
    return np.array([n]), np.array([m]), t, np.array([b]), np.array([v]), tb


def sparse(rng, k):
    """Channels like the high-energy end of a long burst: few counts, a background with a variance up to 200 times its counts."""
    n = rng.poisson(rng.uniform(0.0, 8.0, k)).astype(float)
    b = rng.uniform(0.0, 20.0, k)
    v = b * rng.uniform(0.2, 200.0, k) + rng.uniform(0.01, 5.0, k)
    m = rng.uniform(0.0, 3.0, k) * rng.choice([0.01, 0.1, 1.0, 10.0], k)
    t = rng.uniform(0.5, 60.0)
    return n, m, t, b, v, t * rng.choice([1.0, 0.5, 2.0])


def test_a_sparse_channel_gets_the_likelihood_maximum():
    """5 counts, 8 background counts with a variance of 625, 10 s, and a model asking for 20 counts: GDT gives NaN, and the value the
    old guard gave (+143.3) rewarded the fit. The likelihood's maximum is at a background of -1.48 counts/s, which leaves 5.2 counts."""
    args = one(2.0)
    assert np.isnan(gdt(*args))
    assert safe_pgstat(*args) == pytest.approx(brute_force(*args), rel=1e-10)
    assert safe_pgstat(*args) == pytest.approx(-0.419758, abs=1e-6)


def test_every_channel_is_the_maximum_over_the_background():
    rng = np.random.default_rng(27)
    gaps = []
    for _ in range(40):
        n, m, t, b, v, tb = sparse(rng, 10)
        for i in range(len(n)):
            args = (n[i:i + 1], m[i:i + 1], t, b[i:i + 1], v[i:i + 1], tb)
            want = brute_force(*args)
            gaps.append(abs(safe_pgstat(*args) - want) / max(1.0, abs(want)))
    assert max(gaps) < 1e-9


def test_where_gdt_is_finite_the_two_are_identical():
    rng = np.random.default_rng(11)
    counts = rng.poisson(20.0, 100).astype(float)
    counts[:5] = 0.0
    model = rng.uniform(0.1, 2.0, 100)
    background = rng.uniform(5.0, 15.0, 100)
    ordinary = (counts, model, 10.0, background, background.copy(), 10.0)
    assert np.isfinite(gdt(*ordinary)) and safe_pgstat(*ordinary) == gdt(*ordinary)
    nan_seen = finite_seen = 0
    for _ in range(200):
        n, m, t, b, v, tb = sparse(rng, 20)
        for i in range(len(n)):
            args = (n[i:i + 1], m[i:i + 1], t, b[i:i + 1], v[i:i + 1], tb)
            if np.isfinite(gdt(*args)):
                finite_seen += 1
                assert safe_pgstat(*args) == gdt(*args)
            else:
                nan_seen += 1
                assert np.isfinite(safe_pgstat(*args))
    assert nan_seen > 100 and finite_seen > 100           # both cases really were met


def test_nothing_jumps_where_the_root_changes():
    """GDT's first root reaches zero where the model rate is n v / (t v - t_b b); either side of that the value must be continuous."""
    t = tb = 10.0
    n, b, v = 5.0, 8.0, 625.0
    edge = n * v / (t * v - tb * b)
    below, above = safe_pgstat(*one(edge * (1 - 1e-9))), safe_pgstat(*one(edge * (1 + 1e-9)))
    assert np.isfinite(gdt(*one(edge * (1 - 1e-6)))) and np.isnan(gdt(*one(edge * (1 + 1e-6))))
    assert abs(above - below) < 1e-8
    values = [safe_pgstat(*one(x)) for x in np.linspace(0.3, 3.0, 271)]
    assert np.all(np.isfinite(values)) and np.max(np.abs(np.diff(values))) < 0.05


def test_an_empty_channel_is_the_manuals_formula():
    """B.21 of the XSPEC manual: t m + b t/t_b - v (t/t_b)^2 / 2, the same as GDT's."""
    n, m, b, v = np.array([0.0]), np.array([0.7]), np.array([8.0]), np.array([625.0])
    want = -(10.0 * 0.7 + 8.0 * (10.0 / 5.0) - 625.0 * (10.0 / 5.0) ** 2 / 2.0)
    assert safe_pgstat(n, m, 10.0, b, v, 5.0) == pytest.approx(want, rel=1e-14)
    assert safe_pgstat(n, m, 10.0, b, v, 5.0) == gdt(n, m, 10.0, b, v, 5.0)


def test_the_refits_change_only_their_way_in_the_tables(tmp_path, monkeypatch):
    """zhu.pg_refits.apply on a made-up table: only their way's fields of the refitted row change, our rule's and the set-up's stay as
    they were, a column the refit needs goes where the batch puts it (empty in the other row), the old table is kept, and a second
    apply changes nothing."""
    import csv
    import pandas as pd
    from zhu import pg_refits as P
    root = tmp_path / "coppin"
    (root / "100101A").mkdir(parents=True)
    table = root / "100101A" / "spectra_zhu2026.csv"
    header = ["label", "t_start", "t_stop", "model", "Epeak", "zhu_statistic", "zhu_channels", "zhu_band_stat", "zhu_model",
              "zhu_dbic_next", "zhu_Epeak", "zhu_flags", "seconds_zhu", "ways"]
    pe = ["PE", "-1.0", "0.5", "Band", "123.456789", "PGSTAT (guarded)", "100", "-500000000.0", "band", "", "300.0",
          "no_model_fully_constrained", "12.5", "ours zhu"]
    me = ["ME", "0.5", "10.0", "Comptonized", "456.0", "PGSTAT (guarded)", "120", "130.25", "cpl", "3.5", "456.1", "", "20.0", "ours zhu"]
    with open(table, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, pe, me])
    before = table.read_text()
    out = tmp_path / "pg_refits.csv"
    pd.DataFrame([dict(sample="coppin", burst="100101A", label="PE", t_start=-1.0, t_stop=0.5, modes="zhu2026", new_zhu_channels=100,
                       new_zhu_band_stat=101.5, new_zhu_model="pl_bb", new_zhu_dbic_next=0.8, new_zhu_Epeak=10.0,
                       new_zhu_flags="no_model_fully_constrained chosen_model_has_no_epeak", new_seconds_zhu=30.0,
                       new_zhu_model_with_epeak="cpl_bb")]).to_csv(out, index=False)
    monkeypatch.setattr(P, "SAMPLES", {"coppin": (root, None)})
    monkeypatch.setattr(P, "OUT", out)
    monkeypatch.setattr(P, "BACKUP", tmp_path / "backup")
    P.apply()
    after = table.read_text()
    rows = list(csv.reader(after.splitlines()))
    assert rows[0] == header[:10] + ["zhu_model_with_epeak"] + header[10:]
    new_pe = dict(zip(rows[0], rows[1]))
    kept = ("label", "t_start", "t_stop", "model", "Epeak", "zhu_statistic", "ways")      # our rule's fields and the set-up
    assert [new_pe[c] for c in kept] == [pe[header.index(c)] for c in kept]
    theirs = ("zhu_band_stat", "zhu_model", "zhu_model_with_epeak", "zhu_Epeak")
    assert [new_pe[c] for c in theirs] == ["101.5", "pl_bb", "cpl_bb", "10.0"]
    assert new_pe["seconds_zhu"] == "30.0" and new_pe["zhu_channels"] == "100"
    assert rows[2] == me[:10] + [""] + me[10:]
    assert (tmp_path / "backup" / "coppin" / "100101A" / "spectra_zhu2026.csv").read_text() == before
    P.apply()
    assert table.read_text() == after
