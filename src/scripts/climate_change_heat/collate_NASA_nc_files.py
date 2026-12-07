"""
Combine the yearly NEX-GDDP-CMIP6 Malawi files into one file per
model / scenario / variable, and check coverage on the way.

Changes from the previous version:
  - Only YEAR_START..YEAR_END are combined (previously every year on disk,
    so the contents did not match the 2024_2040 label).
  - Each output is checked for missing years, short years and all-NaN days.
  - Each model/scenario is checked for days present in some variables but
    not others. WBGT is computed from several variables, so a day missing
    from any one of them is dropped from WBGT (xarray arithmetic aligns with
    an inner join) or becomes NaN (xr.merge uses an outer join).
  - Two files for the same year (e.g. different variant labels) are reported
    instead of being concatenated.
  - A file that is not NetCDF (e.g. a saved error page) is reported and
    skipped instead of crashing the run.
  - A missing variable folder is reported instead of skipped silently.
  - All problems are listed at the end; exit code 1 if there are any.
  - --models / --scenarios to combine only what was re-downloaded.

Usage:
    python collate_NASA_nc_files.py
    python collate_NASA_nc_files.py --scenarios ssp126
    python collate_NASA_nc_files.py --models MIROC6 --scenarios ssp126
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import xarray as xr

BASE_DIR = Path("/Users/rachelmurray-watson/Documents/Heat_data/NASA_GDDP-CMIP6")
OUT_DIR = BASE_DIR / "Combined"

SCENARIOS = ["ssp126", "ssp245", "ssp585"]
VARIABLES = ["pr", "hurs", "huss", "rlds", "rsds", "sfcWind", "tas", "tasmax", "tasmin"]

YEAR_START = 2024   # supplies the lag for January 2025
YEAR_END = 2041     # 2041 is in TLO_YEARS
# Output names keep the old label so the WBGT script still finds them;
# the files hold YEAR_START-YEAR_END.
OUT_LABEL = "2024_2040"

MIN_DAYS = 360      # shortest valid year (360-day calendars)
SKIP_DIRS = {"Combined"}
YEAR_RE = re.compile(r"_gn_(\d{4})_malawi\.nc$")


NC_SIGNATURES = (b"\x89HDF\r\n\x1a\n", b"CDF\x01", b"CDF\x02", b"CDF\x05")


def is_netcdf(path):
    with open(path, "rb") as fh:
        head = fh.read(8)
    return any(head.startswith(sig) for sig in NC_SIGNATURES)


def year_files(var_dir, variable, model, scenario, problems, tag):
    """Map year -> file for the years in range; report duplicates and bad files."""
    files, outside = {}, 0
    for f in sorted(var_dir.glob(f"{variable}_day_{model}_{scenario}_*_gn_*_malawi.nc")):
        m = YEAR_RE.search(f.name)
        if m is None:
            print(f"   ignoring {f.name} (unexpected name)")
            continue
        year = int(m.group(1))
        if not YEAR_START <= year <= YEAR_END:
            outside += 1
            continue
        if not is_netcdf(f):
            problems.append(f"{tag}: {f.name} is not a NetCDF file (re-download it)")
            continue
        if year in files:
            problems.append(f"{tag}: two files for {year} ({files[year].name}, {f.name})")
            return None
        files[year] = f
    if outside:
        print(f"   {tag}: ignoring {outside} files outside {YEAR_START}-{YEAR_END}")
    return files


def check_coverage(da, problems, tag):
    """Missing years, short years, and days where every cell is NaN."""
    spatial = [d for d in da.dims if d != "time"]
    per_year = da["time"].dt.year.to_series().value_counts().sort_index()
    all_nan = da.isnull().all(dim=spatial).groupby("time.year").sum().compute()
    all_nan = all_nan.to_series()

    missing = [y for y in range(YEAR_START, YEAR_END + 1) if y not in per_year.index]
    if missing:
        problems.append(f"{tag}: missing years {missing}")
    for year, n in per_year.items():
        if n < MIN_DAYS:
            problems.append(f"{tag}: {year} has {n} days")
        n_nan = int(all_nan.get(year, 0))
        if n_nan:
            problems.append(f"{tag}: {year} has {n_nan} all-NaN days")


def combine_one(model, scenario, variable, problems):
    """Combine one variable; return its time index (or None)."""
    tag = f"{model} {scenario} {variable}"
    var_dir = BASE_DIR / model / scenario / variable
    if not var_dir.exists():
        problems.append(f"{tag}: no folder")
        return None

    files = year_files(var_dir, variable, model, scenario, problems, tag)
    if files is None:
        return None
    if not files:
        problems.append(f"{tag}: no files for {YEAR_START}-{YEAR_END}")
        return None

    print(f"-> {tag}: {len(files)} files ({min(files)}-{max(files)})")
    ds = xr.open_mfdataset(
        [files[y] for y in sorted(files)],
        combine="by_coords",
        decode_times=True,
        data_vars="minimal",
        coords="minimal",
        compat="override",
        parallel=False,
    )
    check_coverage(ds[variable], problems, tag)
    times = pd.Index(ds["time"].values)

    out_file = OUT_DIR / f"{variable}_day_{model}_{scenario}_malawi_{OUT_LABEL}.nc"
    ds.to_netcdf(
        out_file,
        format="NETCDF4",
        encoding={variable: {"zlib": True, "complevel": 4}},
    )
    ds.close()
    return times


def check_shared_days(model, scenario, times_by_var, problems):
    """Days that some variables have and others lack (dropped from WBGT)."""
    present = {v: t for v, t in times_by_var.items() if t is not None}
    if len(present) < 2:
        return
    union = None
    for t in present.values():
        union = t if union is None else union.union(t)
    for v, t in present.items():
        lacking = union.difference(t)
        if len(lacking):
            years = sorted({d.year for d in lacking})
            problems.append(
                f"{model} {scenario}: {v} lacks {len(lacking)} days that other "
                f"variables have (years {years}); WBGT drops these days or sets them to NaN"
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None,
                    help="default: every model folder under BASE_DIR")
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = args.models or sorted(
        d.name for d in BASE_DIR.iterdir() if d.is_dir() and d.name not in SKIP_DIRS
    )

    problems = []
    for model in models:
        for scenario in args.scenarios:
            if not (BASE_DIR / model / scenario).exists():
                continue
            times_by_var = {
                v: combine_one(model, scenario, v, problems) for v in VARIABLES
            }
            check_shared_days(model, scenario, times_by_var, problems)

    print("\nDone combining.")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print(f"All outputs cover {YEAR_START}-{YEAR_END} with no gaps.")


if __name__ == "__main__":
    main()
