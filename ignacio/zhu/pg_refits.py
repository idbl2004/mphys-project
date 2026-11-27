"""Zhu et al.'s way fitted again on the windows whose PGSTAT met the case that GDT returns NaN for.

Until 27 Nov safe_pgstat floored the logarithm of a channel's total counts at 1e-12 where GDT's pgstat is NaN (safe_pgstat's docstring
says when that happens). That gave a large, wrong value that rewarded the fit, and in four windows of the batch every model's best fit
sat on it: their PGSTAT is between -2e4 and -1.4e9, where every other fit of the batch has at least 0.6 per channel. Here those windows
are fitted again their way with the corrected statistic, set up exactly as the batch set them up (zhu.refit.set_up_as_batch), with the
batch's time for each model and for the error search.

    python -m zhu.pg_refits list            the windows, with each model's saved PGSTAT
    python -m zhu.pg_refits run             their way fitted again, into results/time_limit_check/pg_refits.csv
    python -m zhu.pg_refits apply           the new values written into the tables, the tables as they were kept in
                                            results/time_limit_check/pg_backup/

apply changes only the fields of their way (the zhu_ columns from zhu_channels on, and seconds_zhu) in those rows. Our rule uses PSTAT,
so its fields are left as they were, as is every other line and field, byte for byte, except where a refit needs a column its table
lacked (GRB 190901A's main emission now chooses PL+BB, so its row names the model whose E_peak is quoted beside it): that column is
added where the batch puts it, empty in the other rows.
"""
import argparse
import csv
import io
import multiprocessing
import shutil

import numpy as np
import pandas as pd

from . import CODE_DIR

SAMPLES = {"zhu": (CODE_DIR / "results" / "zhu", CODE_DIR / "shared" / "zhu_sample.csv"),
           "coppin": (CODE_DIR / "results" / "coppin", CODE_DIR / "shared" / "coppin_sample.csv")}
OUT = CODE_DIR / "results" / "time_limit_check" / "pg_refits.csv"
BACKUP = CODE_DIR / "results" / "time_limit_check" / "pg_backup"
MODELS = ["band", "cpl", "band_bb", "cpl_bb", "pl_bb"]
KEY = ["sample", "burst", "label", "t_start", "t_stop"]
INSERT_AFTER = {"zhu_model_with_epeak": "zhu_dbic_next"}     # where fit_zhu's row puts a column that only some windows have


def their_fields(columns):
    """The fields that their way writes: everything from zhu_channels on that starts with zhu_, and seconds_zhu. The zhu_statistic,
    zhu_nai_keV, zhu_bgo_keV and zhu_excluded before them describe the setup, which doesn't change."""
    start = list(columns).index("zhu_channels")
    return [c for c in list(columns)[start:] if c.startswith("zhu_")] + ["seconds_zhu"]


def broken():
    """One row per window in which some model's saved PGSTAT is below zero, with the modes whose tables hold it."""
    rows = {}
    for sample, (root, table) in SAMPLES.items():
        triggers = pd.read_csv(table, comment="#", index_col=0).trigger
        for path in sorted(root.glob("*/spectra_*.csv")):
            s = pd.read_csv(path, float_precision="round_trip")
            if "zhu_band_stat" not in s:
                continue
            mode, burst = path.stem.replace("spectra_", ""), path.parent.name
            for _, r in s.iterrows():
                stats = {m: r.get(f"zhu_{m}_stat") for m in MODELS}
                if not any(pd.notna(x) and x < 0 for x in stats.values()):
                    continue
                key = (sample, burst, r.label, r.t_start, r.t_stop)
                old = {f"old_{k}": r[k] for k in ("zhu_model", "zhu_Epeak", "zhu_Epeak_err_lo", "zhu_Epeak_err_hi", "zhu_flags")}
                row = rows.setdefault(key, dict(zip(KEY, key), trigger=triggers[burst], modes="", pieces_s=r.pieces_s,
                                                channels=r.zhu_channels, **{f"old_{m}_stat": x for m, x in stats.items()}, **old))
                row["modes"] = (row["modes"] + " " + mode).strip()
    return pd.DataFrame(rows.values())


def _refit(group):
    """Their way on the windows of one burst, with the batch's setup and time limits."""
    from grbtool.windows import Window, cut_out
    from .refit import set_up_as_batch
    from .run import SPECTRUM_MINUTES
    from .spectra import fit_episodes
    sample, name = group["sample"].iloc[0], group["burst"].iloc[0]
    burst, record = set_up_as_batch(name, group["trigger"].iloc[0], SAMPLES[sample][0])
    # fit_episodes keys its table by label, and one burst can have the same label in two modes with other edges, so each window is
    # fitted on its own
    out = []
    for r in group.itertuples():
        window = Window(r.label, cut_out((r.t_start, r.t_stop), record["bad_intervals"]), "precursor" if r.label == "PE" else "main")
        fitted = fit_episodes(burst, [window], workers=1, minutes=SPECTRUM_MINUTES, ways=("zhu",)).iloc[0]
        if fitted.pieces_s != r.pieces_s:
            raise RuntimeError(f"{name} {r.label}: the pieces are now {fitted.pieces_s}, the batch's were {r.pieces_s}")
        out.append({**{k: getattr(r, k) for k in KEY}, "modes": r.modes, "new_code_version": fitted.code_version,
                    **{f"new_{k}": v for k, v in fitted.items() if k.startswith("zhu_") or k in ("seconds_zhu", "zhu_failed")}})
        print(f"{sample} {name} {r.label} {r.t_start}-{r.t_stop}: {fitted.get('zhu_model')} {fitted.get('zhu_Epeak')}", flush=True)
    return out


def run(workers=3):
    table = broken()
    if table.empty:
        print("no window has a PGSTAT below zero, so there is nothing to fit again")
        return None
    OUT.parent.mkdir(parents=True, exist_ok=True)
    groups = [g for _, g in table.groupby(["sample", "burst"], sort=False)]
    rows = []
    with multiprocessing.get_context("fork").Pool(min(workers, len(groups)), maxtasksperchild=1) as pool:
        for part in pool.imap_unordered(_refit, groups):
            rows += part
            table.merge(pd.DataFrame(rows), on=KEY + ["modes"], how="left").to_csv(OUT, index=False)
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


def _with_field(line, at, value):
    """A CSV line with one field inserted at position `at`, its line ending kept."""
    fields = next(csv.reader([line]))
    fields.insert(at, value)
    out = io.StringIO()
    csv.writer(out, lineterminator=line[len(line.rstrip("\r\n")):] or "\n").writerow(fields)
    return out.getvalue()


def apply():
    """Each refitted row's fields of their way written into every table that holds it; every other line and field left as it was. A
    refit can need a column its table doesn't have (zhu_model_with_epeak, when PL+BB is chosen); then the column goes where the batch
    puts it, empty in the table's other rows."""
    refits = pd.read_csv(OUT, float_precision="round_trip", keep_default_na=False, na_values=[""])
    if refits.filter(like="new_zhu_failed").notna().any().any():
        raise SystemExit("a refit failed; see new_zhu_failed")
    changed = 0
    for r in refits.itertuples():
        root = SAMPLES[r.sample][0]
        for mode in r.modes.split():
            path = root / r.burst / f"spectra_{mode}.csv"
            lines = path.read_text().splitlines(keepends=True)
            header = next(csv.reader([lines[0]]))
            for name in [c[4:] for c in refits.columns if c.startswith("new_zhu_") and pd.notna(getattr(r, c))]:
                if name in header:
                    continue
                if name not in INSERT_AFTER:
                    raise SystemExit(f"{path}: the refit has {name}, which the table has no column for")
                at = header.index(INSERT_AFTER[name]) + 1
                lines = [_with_field(line, at, name if i == 0 else "") for i, line in enumerate(lines)]
                header = next(csv.reader([lines[0]]))
            col = {name: i for i, name in enumerate(header)}
            hits = 0
            for n in range(1, len(lines)):
                fields = next(csv.reader([lines[n]]))
                edges = float(fields[col["t_start"]]), float(fields[col["t_stop"]])
                if fields[col["label"]] != r.label or edges != (r.t_start, r.t_stop):
                    continue
                hits += 1
                for name in their_fields(header):
                    new = getattr(r, f"new_{name}", None)
                    missing = new is None or (isinstance(new, float) and np.isnan(new))
                    fields[col[name]] = _text(None if missing else new, like=fields[col[name]])
                out = io.StringIO()
                csv.writer(out, lineterminator=lines[n][len(lines[n].rstrip("\r\n")):] or "\n").writerow(fields)
                lines[n] = out.getvalue()
            if hits != 1:
                raise SystemExit(f"{path}: {hits} rows for {r.label} {r.t_start}-{r.t_stop}")
            backup = BACKUP / r.sample / r.burst / path.name
            if not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, backup)
            path.write_text("".join(lines))
            changed += 1
    print(f"{changed} rows written; the tables as they were are in {BACKUP}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m zhu.pg_refits", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("list", "run", "apply"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    if args.what == "list":
        pd.set_option("display.width", 250)
        table = broken()
        print(table.drop(columns=["trigger", "pieces_s"]).to_string(index=False) if len(table) else "no window has a PGSTAT below zero")
    elif args.what == "run":
        run(args.workers)
    else:
        apply()


if __name__ == "__main__":
    main()
