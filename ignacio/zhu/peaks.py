"""The two-break E_peaks of the saved batch, quoted as the whole model's nuFnu peak, with the peak's own error.

Until 27 Nov a window whose chosen model was the two-break one quoted BandLowBreak's Epeak parameter, the peak of its Band part. With the
break's smoothness of 2 the break still bends the spectrum at that energy, so the whole model can peak far from it when the break is
within about 5 times the peak (GRB 140810A's main emission: 325 keV against 398). grbtool.fitting.fit_window now quotes the whole model's
peak (spectral_fit_tools.lowbreak_peak). This brings the batch's saved rows in line without fitting them again:

- the peak comes from each row's own saved parameters (Eb, alpha1_lb, alpha2_lb, Epeak_lowbreak, beta_lb), so it is exact;
- its error is the profile likelihood on the peak itself (spectral_fit_tools.peak_search), on the window set up exactly as the batch set
  it up (zhu.refit.set_up_as_batch), from the saved fit polished once, with 30 minutes for the search, as the refits have. Where no form
  of the model has the peak as a parameter (alpha1 below alpha2, or the peak at Ec), it is the parameter's error, scaled to the peak.

    python -m zhu.peaks list                    every row it changes, with its peak (seconds)
    python -m zhu.peaks run --workers 4         the errors, into results/time_limit_check/peaks.csv (hours; it resumes)
    python -m zhu.peaks apply                   each row's peak and errors written into its table, the old tables kept in
                                                results/time_limit_check/peaks_backup/
    python -m zhu.peaks refits --workers 3      the 30-minute refits whose model is the two-break one fitted again (after apply)

apply changes only Epeak, Epeak_err_lo and Epeak_err_hi of those rows, and in fit_flags the error_search_failed:errors note. The new
error is used where its search finished and the fit rebuilt from the saved parameters came back within REBUILT_DC of the saved C, so that
it is the same fit. Otherwise (a degenerate fit whose E_peak runs off far above the band, or a rebuild that lands on another fit) the row
keeps the error it had, scaled from the parameter to the peak, and its flags as they were. Every other line and field is left as it
was, byte for byte.
"""
import argparse
import csv
import io
import multiprocessing
import shutil
import time
import warnings

import numpy as np
import pandas as pd

from . import CODE_DIR

SAMPLES = {"zhu": (CODE_DIR / "results" / "zhu", CODE_DIR / "shared" / "zhu_sample.csv"),
           "coppin": (CODE_DIR / "results" / "coppin", CODE_DIR / "shared" / "coppin_sample.csv")}
OUT = CODE_DIR / "results" / "time_limit_check" / "peaks.csv"
BACKUP = CODE_DIR / "results" / "time_limit_check" / "peaks_backup"
SEARCH_MINUTES = 30.0
SHAPE = ["Eb", "alpha1_lb", "alpha2_lb", "Epeak_lowbreak", "beta_lb"]
REBUILT_DC = 2.0           # how far above the saved C the rebuilt fit may come back and still count as the same fit


def saved_params(row):
    """The saved two-break fit as BandLowBreak's full parameter vector (amplitude 1)."""
    eb, a1, a2, ep, beta = (float(row[c]) for c in SHAPE)
    return [1.0, eb, a1, a2, ep, beta, 2.0, 100.0]


def quoted_rows():
    """Every saved row of the batch that quotes the two-break model, one per window (the modes that share a window share its fit)."""
    from spectral_fit_tools import lowbreak_peak
    rows = []
    for sample, (root, _) in SAMPLES.items():
        for path in sorted(root.glob("*/spectra_*.csv")):
            table = pd.read_csv(path, float_precision="round_trip")
            for _, r in table[table.model == "BandLowBreak"].iterrows():
                params = saved_params(r)
                rows.append(dict(sample=sample, burst=path.parent.name, mode=path.stem.replace("spectra_", ""), label=r.label,
                                 t_start=r.t_start, t_stop=r.t_stop, Epeak_parameter=r.Epeak_lowbreak, Epeak_peak=lowbreak_peak(params),
                                 old_lo=r.Epeak_err_lo, old_hi=r.Epeak_err_hi, C_saved=r.C_lowbreak,
                                 shape=" ".join(repr(float(r[c])) for c in SHAPE)))
    t = pd.DataFrame(rows)
    key = ["sample", "burst", "label", "t_start", "t_stop", "shape"]
    modes = t.groupby(key, sort=False)["mode"].apply(lambda m: " ".join(sorted(m)))
    t = t.drop_duplicates(subset=key).set_index(key)
    t["modes"] = modes
    return t.drop(columns="mode").reset_index()


def _burst(group):
    """The errors of every two-break window of one burst."""
    warnings.filterwarnings("ignore")
    from grbtool.fitting import OutOfTime, all_spectra, time_limit
    from grbtool.windows import Window, cut_out
    from spectral_fit_tools import BandLowBreak, cstat, fit_model, peak_search, profile_error, scaled_starts
    from . import spectra as S
    from .io import code_version
    from .refit import set_up_as_batch
    sample, name = group["sample"].iloc[0], group["burst"].iloc[0]
    triggers = pd.read_csv(SAMPLES[sample][1], comment="#", index_col=0).trigger
    try:
        burst, record = set_up_as_batch(name, triggers[name], SAMPLES[sample][0])
        windows = [Window(f"{r.label}_{i}", cut_out((r.t_start, r.t_stop), record["bad_intervals"]),
                          "precursor" if r.label == "PE" else "main") for i, r in enumerate(group.itertuples())]
        spectra, _ = all_spectra(burst, windows)
    except Exception as error:
        return [dict(r._asdict(), failed=f"setup {type(error).__name__}: {error}"[:200]) for r in group.itertuples(index=False)]
    out = []
    for r, window in zip(group.itertuples(index=False), windows):
        began = time.monotonic()
        res = dict(r._asdict(), code_version=code_version())
        try:
            data = S.window_data(burst, window, spectra)
            function = BandLowBreak()
            shape = [1.0] + [float(x) for x in r.shape.split()] + [2.0, 100.0]
            fit = fit_model(*data, function, scaled_starts(function, *data, [shape]), polish=True)
            search, scale = peak_search(function)
            res.update(C_rebuilt=cstat(fit), Epeak_peak_rebuilt=scale * search.default_values[4],
                       form="peak" if scale == 1.0 else "parameter scaled")
            with warnings.catch_warnings(action="ignore"), time_limit(60 * SEARCH_MINUTES):
                lo, hi = profile_error(*data, search, fit, 4)
            res.update(lo=scale * lo, hi=scale * hi)
        except OutOfTime:
            res.update(lo=np.nan, hi=np.nan, failed="OutOfTime")
        except Exception as error:
            res.update(lo=np.nan, hi=np.nan, failed=f"{type(error).__name__}: {error}"[:200])
        res["seconds"] = time.monotonic() - began
        out.append(res)
    return out


def run(workers=4):
    """The errors of every row of quoted_rows(), a burst per worker, saved after each burst. Bursts already in OUT are skipped."""
    from .io import write_csv
    todo = quoted_rows()
    done = pd.read_csv(OUT, float_precision="round_trip") if OUT.exists() else pd.DataFrame(columns=["sample", "burst"])
    finished = set(zip(done["sample"], done["burst"]))
    groups = [g for (s, b), g in todo.groupby(["sample", "burst"], sort=False) if (s, b) not in finished]
    print(f"{len(todo)} windows in {todo.groupby(['sample', 'burst']).ngroups} bursts; {len(groups)} bursts to do", flush=True)
    rows = done.to_dict("records")
    with multiprocessing.get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
        for part in pool.imap_unordered(_burst, groups):
            rows += part
            OUT.parent.mkdir(parents=True, exist_ok=True)
            write_csv(OUT, pd.DataFrame(rows), index=False)
            print(f"{part[0]['sample']} {part[0]['burst']}: {len(part)} windows", flush=True)


def _flags(old, failed):
    """fit_flags with the errors stage's failure note made to say whether the peak's search failed."""
    kept = [f for f in str(old if isinstance(old, str) else "").split() if not f.startswith("error_search_failed:errors:")]
    if isinstance(failed, str) and failed:
        kept.append(f"error_search_failed:errors:{failed.split(':')[0]}")
    return " ".join(kept)


def new_errors(h):
    """(minus, plus, failure note or None) for one row of OUT. The peak's own error where its search finished on the same fit (rebuilt
    within REBUILT_DC of the saved C); otherwise the row's old error scaled from the parameter to the peak, with None so that its flags
    stay as they were."""
    same_fit = np.isfinite(h.get("C_rebuilt", np.nan)) and h.C_rebuilt - h.C_saved <= REBUILT_DC
    finished = not (isinstance(h.get("failed"), str) and h.failed)
    if same_fit and finished:
        return h.lo, h.hi, ""
    scale = h.Epeak_peak / h.Epeak_parameter
    return scale * h.old_lo, scale * h.old_hi, None


def apply():
    """Each changed row's Epeak, errors and failure note written into its table; every other line and field left as it was."""
    peaks = pd.read_csv(OUT, float_precision="round_trip")
    for column in ("lo", "hi", "failed"):
        if column not in peaks:
            peaks[column] = np.nan
    changed = 0
    for sample, (root, _) in SAMPLES.items():
        for path in sorted(root.glob("*/spectra_*.csv")):
            mode, burst = path.stem.replace("spectra_", ""), path.parent.name
            mine = peaks[(peaks["sample"] == sample) & (peaks.burst == burst) & peaks.modes.str.split().apply(lambda m: mode in m)]
            if mine.empty:
                continue
            text = path.read_text()
            lines = text.splitlines(keepends=True)
            header = next(csv.reader([lines[0]]))
            col = {name: i for i, name in enumerate(header)}
            for n in range(1, len(lines)):
                fields = next(csv.reader([lines[n]]))
                if fields[col["model"]] != "BandLowBreak":
                    continue
                shape = " ".join(repr(float(fields[col[c]])) for c in SHAPE)
                hit = mine[(mine.label == fields[col["label"]]) & (mine.t_start == float(fields[col["t_start"]]))
                           & (mine.t_stop == float(fields[col["t_stop"]])) & (mine["shape"] == shape)]
                if len(hit) != 1:
                    raise SystemExit(f"{path}: {len(hit)} matches for the row {fields[col['label']]}")
                h = hit.iloc[0]
                lo, hi, failed = new_errors(h)
                fields[col["Epeak"]] = repr(float(h.Epeak_peak))
                fields[col["Epeak_err_lo"]] = "" if not np.isfinite(lo) else repr(float(lo))
                fields[col["Epeak_err_hi"]] = "" if not np.isfinite(hi) else repr(float(hi))
                if failed is not None:
                    fields[col["fit_flags"]] = _flags(fields[col["fit_flags"]], failed)
                out = io.StringIO()
                csv.writer(out, lineterminator=lines[n][len(lines[n].rstrip("\r\n")):] or "\n").writerow(fields)
                lines[n] = out.getvalue()
                changed += 1
            backup = BACKUP / sample / burst / path.name
            if not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, backup)
            path.write_text("".join(lines))
    print(f"{changed} rows written; the tables as they were are in {BACKUP}")


def refits(workers=3):
    """The 30-minute refits (zhu.refit, results/time_limit_check/refits.csv) brought in line too. Before 27 Nov they kept only the
    two-break fit's Epeak parameter, not its shape, so where the refit's model is the two-break one the window is fitted again with the
    code as it is now (our rule only; their way's refit stays as it was) and its new_* values replaced. Where the batch's own model is
    the two-break one, old_* (copied from the batch when the refits ran) are read again from the batch tables, so run apply first."""
    from .refit import MODES, _refit_burst
    path = CODE_DIR / "results" / "time_limit_check" / "refits.csv"
    table = pd.read_csv(path, float_precision="round_trip")
    again = table[table.new_model == "BandLowBreak"].assign(ours=True, zhu=False)
    groups = [g for _, g in again.groupby(["sample", "burst"], sort=False)]
    print(f"{len(again)} windows of {len(groups)} bursts to refit", flush=True)
    new = []
    with multiprocessing.get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
        for part in pool.imap_unordered(_refit_burst, groups):
            new += part
    key = ["sample", "burst", "label", "t_start", "t_stop"]
    for r in new:
        at = (table[key] == pd.Series({k: r[k] for k in key})).all(axis=1)
        for k, v in r.items():
            if k.startswith("new_") and not k.startswith("new_zhu"):
                if k not in table:
                    table[k] = np.nan if not isinstance(v, str) else None
                table.loc[at, k] = v
    for i, r in table[table.old_model == "BandLowBreak"].iterrows():
        last = [m for m in MODES if m in r.modes.split()][-1]
        batch = pd.read_csv(SAMPLES[r["sample"]][0] / r.burst / f"spectra_{last}.csv", float_precision="round_trip")
        b = batch[(batch.label == r.label) & np.isclose(batch.t_start, r.t_start) & np.isclose(batch.t_stop, r.t_stop)].iloc[0]
        table.loc[i, ["old_Epeak", "old_lo", "old_hi"]] = [b.Epeak, b.Epeak_err_lo, b.Epeak_err_hi]
    backup = BACKUP / "refits.csv"
    if not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
    table.to_csv(path, index=False)
    print(f"{len(new)} refits replaced; the table as it was is in {backup}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m zhu.peaks", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("list", "run", "apply", "refits"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.what == "list":
        t = quoted_rows()
        t["change"] = t.Epeak_peak / t.Epeak_parameter - 1
        pd.set_option("display.width", 220)
        print(t.drop(columns="shape").round(3).to_string(index=False))
        print(f"{len(t)} windows in {t.groupby(['sample', 'burst']).ngroups} bursts")
    elif args.what == "run":
        run(args.workers)
    elif args.what == "apply":
        apply()
    else:
        refits(args.workers)


if __name__ == "__main__":
    main()
