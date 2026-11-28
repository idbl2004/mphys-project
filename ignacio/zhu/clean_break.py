"""My rule's choice of model in the saved batch, brought in line with the clean-break test as it is now (28 Nov).

Two things changed in grbtool.fitting. The test for a clean break now wants both slopes of the two-break model off their limits, not just
the one below the break: with alpha2 at -1.99 the nuFnu spectrum is flat above the break, and at +2 the fit is a bump the model can't
make any narrower, so in neither case is the break measured. And near alpha2 = -2 the minimisers can't follow a long, narrow valley
(spectral_fit_tools.settle_lowbreak), so every two-break fit with alpha2 below -1 is now also fitted with alpha2 held fixed at values
from -1 to its limit, the bottom of those fits found between them and the model freed from there, and the lower C is kept. GRB
211211A's 27-66 s (notebook 14) is where both showed up.

The batch's rows were made before this. Which of them it changes is found from the saved fits, without fitting everything again. Every
window that quotes the two-break model, and every window that quotes Band or the Comptonized while its two-break fit is better than Band's
at all (Band's C minus the two-break's above WITHIN_REACH, 0), is set up exactly as the batch set it up (zhu.refit.set_up_as_batch). Its
saved two-break fit is rebuilt from the saved shape and settled, and the rule is applied to the lower C of the saved and settled fits. The
windows whose choice changes, and the ones that keep the two-break model while settling moves its whole peak by more than 1%, are then
fitted again by my rule, with the code as it is now and the batch's time for each step, and their rows of my rule replaced.

    python -m zhu.clean_break screen --workers 2    the saved fits checked, into results/time_limit_check/clean_break_screen.csv
    python -m zhu.clean_break run --workers 2       the windows whose choice or two-break peak changes fitted again (clean_break.csv)
    python -m zhu.clean_break apply                 my rule's fields of those rows written into the tables, the tables as they were
                                                    kept in results/time_limit_check/clean_break_backup/
    python -m zhu.clean_break late --workers 2      after apply: the 30-minute refits (zhu.refit, notebook 33) of those windows made
                                                    again, and the refits of windows no longer late taken out

apply replaces my rule's fields (OURS) in every mode that shares the window; their way's fields, the row's other fields and every other
line are left as they were, byte for byte. Each step resumes where it stopped.
"""
import argparse
import csv
import io
import multiprocessing
import shutil
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import CODE_DIR

SAMPLES = {"zhu": (CODE_DIR / "results" / "zhu", CODE_DIR / "shared" / "zhu_sample.csv"),
           "coppin": (CODE_DIR / "results" / "coppin", CODE_DIR / "shared" / "coppin_sample.csv")}
CHECKS = CODE_DIR / "results" / "time_limit_check"
SCREEN = CHECKS / "clean_break_screen.csv"
OUT = CHECKS / "clean_break.csv"
BACKUP = CHECKS / "clean_break_backup"
KEY = ["sample", "burst", "label", "t_start", "t_stop"]
SHAPE = ["Eb", "alpha1_lb", "alpha2_lb", "Epeak_lowbreak", "beta_lb"]
WITHIN_REACH = 0.0          # Band's C minus the two-break's, above which a lower two-break C could cross the threshold: the held fits
                            #   have lowered a two-break C by as much as 7.5 (GRB 211211A's 27-66 s), so every window where it beats Band
NAMES = {"Band": "band", "Comptonized": "cpl", "BandLowBreak": "lowbreak"}
OURS = ["gross_counts", "net_counts", "sigma", "usable", "measured", "model", "Epeak", "Epeak_err_lo", "Epeak_err_hi", "alpha", "alpha_err",
        "beta", "beta_err", "flux", "flux_err", "cstat", "dof", "Epeak_cpl", "Epeak_cpl_err", "Epeak_cpl_limit_lo", "Epeak_cpl_limit_hi",
        "alpha_cpl", "C_cpl", "dof_cpl", "Epeak_band", "Epeak_band_err", "alpha_band", "beta_band", "C_band", "flux_band",
        "Epeak_lowbreak", "Eb", "alpha1_lb", "alpha2_lb", "beta_lb", "C_lowbreak", "pl_index", "C_pl", "kT", "C_bb", "flux_cpl",
        "fit_flags", "ran_out", "seconds_band", "seconds_cpl", "seconds_two_break", "seconds_pl", "seconds_bb", "seconds_errors",
        "fluence", "seconds_ours"]


def candidates():
    """One row per window (and saved two-break fit) that the new test could change: the ones quoting the two-break model, and the ones
    quoting Band or the Comptonized with Band's C more than WITHIN_REACH above the two-break's. The modes that share a window share its
    fits, and are listed together."""
    rows = []
    for sample, (root, table) in SAMPLES.items():
        triggers = pd.read_csv(table, comment="#", index_col=0).trigger
        for path in sorted(root.glob("*/spectra_*.csv")):
            t = pd.read_csv(path, float_precision="round_trip")
            if "model" not in t:
                continue
            reach = t.model.isin(["Band", "Comptonized"]) & (t.C_band - t.C_lowbreak > WITHIN_REACH)
            for _, r in t[(t.model == "BandLowBreak") | reach].iterrows():
                rows.append(dict(sample=sample, burst=path.parent.name, trigger=triggers[path.parent.name],
                                 mode=path.stem.replace("spectra_", ""), label=r.label, t_start=r.t_start, t_stop=r.t_stop,
                                 old_model=r.model, old_Epeak=r.Epeak, C_band=r.C_band, C_cpl=r.C_cpl, Epeak_band=r.Epeak_band,
                                 alpha_band=r.alpha_band, beta_band=r.beta_band, C_saved=r.C_lowbreak,
                                 shape=" ".join(repr(float(r[c])) for c in SHAPE)))
    t = pd.DataFrame(rows)
    key = KEY + ["shape"]
    modes = t.groupby(key, sort=False)["mode"].apply(lambda m: " ".join(sorted(m)))
    t = t.drop_duplicates(subset=key).set_index(key)
    t["modes"] = modes
    return t.drop(columns="mode").reset_index()


def choice(r, params, c_lowbreak):
    """What grbtool.fitting.choose_model picks for this window with this two-break fit and the window's saved Band and Comptonized fits."""
    from grbtool.fitting import choose_model
    from spectral_fit_tools import BandLowBreak
    fit = lambda c, p: SimpleNamespace(statistic=c / 2.0, parameters=np.asarray(p, dtype=float))
    fits = dict(band=(None, fit(r.C_band, [1.0, r.Epeak_band, r.alpha_band, r.beta_band])), cpl=(None, fit(r.C_cpl, [1.0, 1.0, 1.0])),
                lowbreak=(BandLowBreak(), fit(c_lowbreak, list(params[:6]))))
    return choose_model(fits)[0]


def _screen_burst(group):
    """The saved two-break fits of one burst's candidate windows, rebuilt and settled, and the rule applied to the lower C."""
    warnings.filterwarnings("ignore")
    from grbtool.fitting import OutOfTime, all_spectra, time_limit
    from grbtool.windows import Window, cut_out
    from spectral_fit_tools import BandLowBreak, cstat, fit_model, lowbreak_peak, scaled_starts, settle_lowbreak
    from . import spectra as S
    from .refit import set_up_as_batch
    sample, name = group["sample"].iloc[0], group["burst"].iloc[0]
    try:
        burst, record = set_up_as_batch(name, group["trigger"].iloc[0], SAMPLES[sample][0])
        windows = [Window(f"{r.label}_{i}", cut_out((r.t_start, r.t_stop), record["bad_intervals"]),
                          "precursor" if r.label == "PE" else "main") for i, r in enumerate(group.itertuples())]
        spectra, _ = all_spectra(burst, windows)
    except Exception as error:
        return [dict(r._asdict(), failed=f"setup {type(error).__name__}: {error}"[:200]) for r in group.itertuples(index=False)]
    out = []
    for r, window in zip(group.itertuples(index=False), windows):
        began = time.monotonic()
        res = dict(r._asdict())
        saved = [1.0] + [float(x) for x in r.shape.split()] + [2.0, 100.0]
        try:
            with time_limit(1800):
                data = S.window_data(burst, window, spectra)
                lb = BandLowBreak()
                fit = fit_model(*data, lb, scaled_starts(lb, *data, [saved]), polish=True)
                c_rebuilt, rebuilt = cstat(fit), list(lb.default_values)
                fit, _ = settle_lowbreak(*data, lb, fit)
                c_settled, settled = cstat(fit), list(lb.default_values)
            best_c, best = (c_settled, settled) if c_settled < r.C_saved - 1e-6 else (r.C_saved, saved)
            new = choice(r, best, best_c)
            res.update(C_rebuilt=c_rebuilt, C_settled=c_settled, alpha2_settled=settled[3], peak_settled=lowbreak_peak(settled),
                       settled_is_lower=bool(c_settled < r.C_saved - 1e-6), C_best=best_c, alpha2_best=best[3],
                       old_choice=NAMES[r.old_model], new_choice=new, changes=bool(new != NAMES[r.old_model]))
        except OutOfTime:
            res.update(failed="OutOfTime")
        except Exception as error:
            res.update(failed=f"{type(error).__name__}: {error}"[:200])
        res["seconds"] = time.monotonic() - began
        out.append(res)
    return out


def _pool(function, groups, workers):
    with multiprocessing.get_context("fork").Pool(max(1, min(workers, len(groups))), maxtasksperchild=1) as pool:
        yield from pool.imap_unordered(function, groups)


def screen(workers=2):
    """Every candidate window checked, a burst per worker, the table rewritten after each burst. Bursts already in SCREEN are skipped."""
    from .io import write_csv
    todo = candidates()
    done = pd.read_csv(SCREEN, float_precision="round_trip") if SCREEN.exists() else pd.DataFrame(columns=["sample", "burst"])
    finished = set(zip(done["sample"], done["burst"].astype(str)))
    groups = [g for (s, b), g in todo.groupby(["sample", "burst"], sort=False) if (s, str(b)) not in finished]
    print(f"{len(todo)} windows in {todo.groupby(['sample', 'burst']).ngroups} bursts; {len(groups)} bursts to do", flush=True)
    rows = done.to_dict("records")
    for part in _pool(_screen_burst, groups, workers):
        rows += part
        CHECKS.mkdir(parents=True, exist_ok=True)
        write_csv(SCREEN, pd.DataFrame(rows), index=False)
        for r in part:
            print(f"{r['sample']} {r['burst']} {r['label']} ({r['modes']}): " + (f"failed {r['failed']}" if r.get("failed") else
                  f"{r['old_choice']} -> {r['new_choice']}, C saved {r['C_saved']:.3f}, settled {r['C_settled']:.3f} "
                  f"(alpha2 {r['alpha2_settled']:.3f})"), flush=True)
    t = pd.DataFrame(rows)
    print(f"{len(t)} windows checked, {int(t.get('failed', pd.Series(dtype=object)).notna().sum())} failed; "
          f"the choice changes in {int(t.changes.fillna(False).astype(bool).sum())}")


def _refit(group):
    """My rule on one burst's changed windows, with the batch's setup and time for each step; each window fitted on its own, since one
    burst can have the same label in two modes with other edges."""
    from grbtool.windows import Window, cut_out
    from .refit import set_up_as_batch
    from .run import SPECTRUM_MINUTES
    from .spectra import fit_episodes
    sample, name = group["sample"].iloc[0], group["burst"].iloc[0]
    burst, record = set_up_as_batch(name, group["trigger"].iloc[0], SAMPLES[sample][0])
    out = []
    for r in group.itertuples():
        window = Window(r.label, cut_out((r.t_start, r.t_stop), record["bad_intervals"]), "precursor" if r.label == "PE" else "main")
        fitted = fit_episodes(burst, [window], workers=1, minutes=SPECTRUM_MINUTES, ways=("ours",)).iloc[0]
        out.append({**{k: getattr(r, k) for k in KEY}, "modes": r.modes, "old_model": r.old_model, "old_Epeak": r.old_Epeak,
                    "new_code_version": fitted.code_version, **{f"new_{k}": fitted.get(k) for k in OURS + ["ours_failed"]}})
        print(f"{sample} {name} {r.label} {r.t_start}-{r.t_stop}: {r.old_model} {r.old_Epeak:.4g} -> {fitted.get('model')} "
              f"{fitted.get('Epeak', np.nan):.4g} keV", flush=True)
    return out


PEAK_MOVES = 0.01           # a window that keeps the two-break model is fitted again too if settling moves its whole peak by more than this


def run(workers=2):
    """The windows whose choice the screen says changes, and the ones that keep the two-break model while the settled fit is lower in C
    and moves its whole peak by more than PEAK_MOVES, fitted again. The table is rewritten after each burst; bursts already in OUT are
    skipped."""
    from .io import write_csv
    s = pd.read_csv(SCREEN, float_precision="round_trip")
    if "failed" in s and s.failed.notna().any():
        raise SystemExit("the screen failed on some windows; see its failed column")
    kept = (s.old_choice == "lowbreak") & (s.new_choice == "lowbreak") & s.settled_is_lower.astype(bool)
    moves = kept & ((s.peak_settled / s.old_Epeak - 1.0).abs() > PEAK_MOVES)
    todo = s[s.changes.astype(bool) | moves]
    done = pd.read_csv(OUT, float_precision="round_trip") if OUT.exists() else pd.DataFrame(columns=["sample", "burst"])
    finished = set(zip(done["sample"], done["burst"].astype(str)))
    groups = [g for (a, b), g in todo.groupby(["sample", "burst"], sort=False) if (a, str(b)) not in finished]
    print(f"{len(todo)} windows of {todo.groupby(['sample', 'burst']).ngroups} bursts change; {len(groups)} bursts to fit", flush=True)
    rows = done.to_dict("records")
    for part in _pool(_refit, groups, workers):
        rows += part
        write_csv(OUT, pd.DataFrame(rows), index=False)
    return pd.read_csv(OUT)


def _text(value, like=""):
    """A value as pandas' to_csv writes it, a whole number written as 341.0 where the table's old field was written that way."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)) or (isinstance(value, (float, np.floating)) and float(value).is_integer() and "." not in like):
        return str(int(value)) if "." not in like else repr(float(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


def apply():
    """Each refitted row's fields of my rule written into every table that holds the window; every other line and field left as it was.
    A field the table has no column for is left out and named."""
    refits = pd.read_csv(OUT, float_precision="round_trip", keep_default_na=False, na_values=[""])
    if "new_ours_failed" in refits and refits.new_ours_failed.notna().any():
        raise SystemExit("a refit failed; see new_ours_failed")
    changed, missing = 0, set()
    for r in refits.itertuples():
        root = SAMPLES[r.sample][0]
        for mode in r.modes.split():
            path = root / str(r.burst) / f"spectra_{mode}.csv"
            lines = path.read_text().splitlines(keepends=True)
            header = next(csv.reader([lines[0]]))
            col = {name: i for i, name in enumerate(header)}
            hits = 0
            for n in range(1, len(lines)):
                fields = next(csv.reader([lines[n]]))
                edges = float(fields[col["t_start"]]), float(fields[col["t_stop"]])
                if fields[col["label"]] != r.label or edges != (r.t_start, r.t_stop):
                    continue
                hits += 1
                for name in OURS:
                    if name not in col:
                        missing.add(name)
                        continue
                    new = getattr(r, f"new_{name}", None)
                    absent = new is None or (isinstance(new, float) and np.isnan(new))
                    fields[col[name]] = _text(None if absent else new, like=fields[col[name]])
                out = io.StringIO()
                csv.writer(out, lineterminator=lines[n][len(lines[n].rstrip("\r\n")):] or "\n").writerow(fields)
                lines[n] = out.getvalue()
            if hits != 1:
                raise SystemExit(f"{path}: {hits} rows for {r.label} {r.t_start}-{r.t_stop}")
            backup = BACKUP / r.sample / str(r.burst) / path.name
            if not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, backup)
            path.write_text("".join(lines))
            changed += 1
    print(f"{changed} rows written; the tables as they were are in {BACKUP}"
          + (f"; columns no table had, left out: {', '.join(sorted(missing))}" if missing else ""))


def late(workers=2):
    """After apply, the 30-minute refits of zhu.refit (results/time_limit_check/refits.csv, notebook 33) made the refits of the late list
    as it is now. The list is worked out again from the tables (zhu.refit.late_windows). A window whose rows apply touched gets its
    refit of my rule made again with the code as it is now, and so does one whose refit quotes the two-break model and fails the test
    as it is now (its saved fit rebuilt and settled, as in screen). Either keeps its refit of their way, which the test doesn't change.
    A window new to the list gets both refits, and every other window keeps its refits as they were. A refit whose window is no longer
    on the list is left out. The table as it was is kept in BACKUP."""
    from .refit import OUT as LATE_DIR, _refit_burst, late_windows
    path = LATE_DIR / "refits.csv"
    old = pd.read_csv(path, float_precision="round_trip")
    now = late_windows()
    as_key = lambda t: list(map(tuple, t[KEY].astype({"burst": str}).itertuples(index=False)))
    old.index, now.index = as_key(old), as_key(now)
    touched = set(as_key(pd.read_csv(OUT, float_precision="round_trip")))
    two = old[(old.new_model == "BandLowBreak").to_numpy() & np.array([k in now.index and k not in touched for k in old.index], dtype=bool)]
    rows = [dict(sample=r["sample"], burst=str(r.burst), trigger=now.loc[[k], "trigger"].iloc[0], label=r.label, t_start=r.t_start,
                 t_stop=r.t_stop, old_model=r.new_model, old_Epeak=r.new_Epeak, C_band=r.new_C_band, C_cpl=r.new_C_cpl,
                 Epeak_band=r.new_Epeak_band, alpha_band=np.nan, beta_band=np.nan, C_saved=r.new_C_lowbreak, modes=r.modes,
                 shape=" ".join(repr(float(r[f"new_{c}"])) for c in SHAPE)) for k, r in two.iterrows()]
    checked = [x for part in _pool(_screen_burst, [g for _, g in pd.DataFrame(rows).groupby(["sample", "burst"], sort=False)], workers)
               for x in part] if rows else []
    if any(x.get("failed") for x in checked):
        raise SystemExit("rebuilding a refit's two-break fit failed: " + "; ".join(f"{x['burst']} {x['label']}: {x['failed']}"
                                                                                     for x in checked if x.get("failed")))
    fails = {(x["sample"], str(x["burst"]), x["label"], x["t_start"], x["t_stop"]) for x in checked if x["new_choice"] != "lowbreak"}
    print(f"{len(checked)} refits that quote the two-break model checked; {len(fails)} fail the test as it is now: "
          + ", ".join(f"{k[1]} {k[2]}" for k in sorted(fails)), flush=True)
    touched |= fails
    new_cols = [c for c in old.columns if c.startswith("new_")]
    ours_cols = [c for c in new_cols if not c.startswith("new_zhu")]
    theirs_cols = [c for c in new_cols if c.startswith("new_zhu")]
    todo = now[[k in touched or k not in old.index for k in now.index]].copy()
    todo["zhu"] = [bool(r.zhu) and k not in old.index for k, r in todo.iterrows()]
    print(f"{len(now)} late windows now ({len(old)} before); {len(set(old.index) - set(now.index))} refits left out; "
          f"{len(todo)} windows to refit", flush=True)
    made_path = CHECKS / "clean_break_late_refits.csv"      # each burst's refits as they finish, so a stopped run keeps them
    made = {}
    if made_path.exists():
        for r in pd.read_csv(made_path, float_precision="round_trip").to_dict("records"):
            if not _failure(r):                                 # a refit that failed is tried again
                made[tuple(str(r[c]) if c == "burst" else r[c] for c in KEY)] = r
    groups = [g.reset_index(drop=True) for _, g in todo.groupby(["sample", "burst"], sort=False)
              if not all((r["sample"], str(r.burst), r.label, r.t_start, r.t_stop) in made for _, r in g.iterrows())]
    for part in _pool(_refit_burst, groups, workers):
        for r in part:
            made[tuple(str(r[c]) if c == "burst" else r[c] for c in KEY)] = r
        pd.DataFrame(list(made.values())).to_csv(made_path, index=False)
    failed = {k: _failure(r) for k, r in made.items() if _failure(r)}
    if failed:
        raise SystemExit(f"a refit failed, so {path} is left as it was: " + "; ".join(f"{k[1]} {k[2]}: {why}" for k, why in failed.items()))
    records = []
    for k, r in now.iterrows():
        rec = r.to_dict()
        rec.update(dict.fromkeys(new_cols))
        if k in old.index:
            before = old.loc[[k]].iloc[0]
            for c in (theirs_cols if k in made else new_cols):
                rec[c] = before[c]
        for name, value in made.get(k, {}).items():
            if name.startswith("new_") and (name in ours_cols or k not in old.index or name not in theirs_cols):
                rec[name] = value
        records.append(rec)
    extra = sorted({c for rec in records for c in rec} - set(now.columns) - set(new_cols))
    table = pd.DataFrame(records, columns=list(now.columns) + new_cols + extra)
    backup = BACKUP / "refits.csv"
    if not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
    table.to_csv(path, index=False)
    print(f"{len(made)} windows refitted; the table as it was is in {backup}")


def _failure(r):
    """Why a refit row of zhu.refit failed (its setup, my rule's fit or their way's), or None."""
    return next((r[c] for c in ("failed", "new_failed", "new_zhu_failed") if isinstance(r.get(c), str) and r[c]), None)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m zhu.clean_break", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("screen", "run", "apply", "late"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    {"screen": screen, "run": run, "apply": lambda workers: apply(), "late": late}[args.what](args.workers)


if __name__ == "__main__":
    main()
