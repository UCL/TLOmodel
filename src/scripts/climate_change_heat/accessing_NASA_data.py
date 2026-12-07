"""
Scan the raw NEX-GDDP-CMIP6 directory tree for missing OR corrupt
(model, variable, year) combinations, then download just those files
via THREDDS NCSS.

Faster version (Dec 2026):
  - Only the years the analysis uses (default 2024-2041: 2024 supplies the
    first month's lag, 2025-2040 are projected, 2041 is in TLO_YEARS).
  - Cheap file check: size, NetCDF/HDF5 signature, and size against the other
    years of the same model/variable (catches truncated downloads). The full
    xarray open is optional (--full-check).
  - Parallel downloads (default 4 at a time) with retries, instead of one at
    a time with a fixed 1 s pause.
  - Downloads go to a .part file that is renamed when complete, so an
    interrupted download never leaves a half-written file.
  - --dry-run no longer deletes anything (it previously deleted corrupt files).
  - GISS-E2-1-G dropped (excluded from the ensemble: all-NaN WBGT).

Usage:
    python find_and_download_missing_NASA_data.py --dry-run          # scan only
    python find_and_download_missing_NASA_data.py                    # scan + download
    python find_and_download_missing_NASA_data.py --models MIROC6    # one model
    python find_and_download_missing_NASA_data.py --scenarios ssp126 ssp245 ssp585
    python find_and_download_missing_NASA_data.py --years 2024 2070  # all years
    python find_and_download_missing_NASA_data.py --workers 6 --full-check
"""

import argparse
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

# ============================================================================
# Configuration
# ============================================================================

BASE_DIR = Path("/Users/rachelmurray-watson/Documents/Heat_data/NASA_GDDP-CMIP6")

SCENARIOS = ["ssp126"]          # override with --scenarios
VARIABLES = ["pr", "hurs", "huss", "rlds", "rsds", "sfcWind", "tas", "tasmax", "tasmin"]
YEAR_RANGE = (2024, 2041)       # inclusive; override with --years START END

ACTIVE_MODELS = [
    "ACCESS-ESM1-5",
    "CMCC-ESM2",
    "MPI-ESM1-2-HR",
    "CMCC-CM2-SR5",
    "ACCESS-CM2",
    "MIROC6",
    "CanESM5",
    "MIROC-ES2L",
    # "GISS-E2-1-G",   # excluded from the ensemble (all-NaN WBGT)
]

VARIANT_OVERRIDES = {
    "UKESM1-0-LL": "r1i1p1f2",
    "MIROC-ES2L": "r1i1p1f2",
}
DEFAULT_VARIANT = "r1i1p1f1"

# Malawi bounding box
NORTH = -9.36366167
SOUTH = -17.12627881
WEST = 32.67161823
EAST = 35.91841716

NCSS_BASE = "https://ds.nccs.nasa.gov/thredds/ncss/grid/AMES/NEX/GDDP-CMIP6"
TIMEOUT = 300
RETRIES = 3
DEFAULT_WORKERS = 4
SMALL_FRACTION = 0.5   # a file under half its siblings' median size is treated as truncated

NC_SIGNATURES = (b"\x89HDF\r\n\x1a\n", b"CDF\x01", b"CDF\x02", b"CDF\x05")

# ============================================================================
# Helpers
# ============================================================================


def variant_for(model: str) -> str:
    return VARIANT_OVERRIDES.get(model, DEFAULT_VARIANT)


def local_path(model: str, scenario: str, variable: str, year: int) -> Path:
    return (BASE_DIR / model / scenario / variable
            / f"{variable}_day_{model}_{scenario}_{variant_for(model)}_gn_{year}_malawi.nc")


def remote_url(model: str, scenario: str, variable: str, year: int) -> str:
    variant = variant_for(model)
    return (
        f"{NCSS_BASE}/{model}/{scenario}/{variant}/{variable}/"
        f"{variable}_day_{model}_{scenario}_{variant}_gn_{year}_v2.0.nc"
        f"?var={variable}"
        f"&north={NORTH}&south={SOUTH}&west={WEST}&east={EAST}"
        f"&horizStride=1"
        f"&time_start={year}-01-01T12:00:00Z"
        f"&time_end={year}-12-31T12:00:00Z"
        f"&accept=netcdf4&addLatLon=true"
    )


def has_nc_signature(path: Path) -> bool:
    with open(path, "rb") as fh:
        head = fh.read(8)
    return any(head.startswith(sig) for sig in NC_SIGNATURES)


def full_check(path: Path) -> tuple[bool, str]:
    import xarray as xr   # only needed with --full-check
    try:
        xr.open_dataset(path, engine="netcdf4").close()
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"unreadable ({e})"


# ============================================================================
# Scan
# ============================================================================


def scan(models, scenarios, years, do_full_check) -> list[tuple]:
    """Return (model, scenario, variable, year, reason) for every bad file."""
    bad = []
    for model in models:
        for scenario in scenarios:
            for variable in VARIABLES:
                paths = {y: local_path(model, scenario, variable, y) for y in years}
                sizes = {y: p.stat().st_size for y, p in paths.items() if p.exists()}
                nonzero = [s for s in sizes.values() if s > 0]
                median = statistics.median(nonzero) if nonzero else 0

                for y, p in paths.items():
                    if y not in sizes:
                        reason = "missing"
                    elif sizes[y] == 0:
                        reason = "zero bytes"
                    elif not has_nc_signature(p):
                        reason = "not a NetCDF file"
                    elif median and sizes[y] < SMALL_FRACTION * median:
                        reason = f"truncated? ({sizes[y] / 1e6:.1f} MB vs median {median / 1e6:.1f} MB)"
                    elif do_full_check:
                        ok, why = full_check(p)
                        reason = None if ok else why
                    else:
                        reason = None
                    if reason:
                        bad.append((model, scenario, variable, y, reason))

    print("=" * 70)
    print(f"Scan: {len(models)} models x {len(scenarios)} scenarios x {len(VARIABLES)} variables "
          f"x {len(years)} years ({years[0]}-{years[-1]})")
    print("=" * 70)
    if not bad:
        print("  Nothing missing: all files present and valid.")
    else:
        groups = {}
        for m, s, v, y, r in bad:
            groups.setdefault((m, s, v), []).append((y, r))
        for (m, s, v), items in sorted(groups.items()):
            yrs = [y for y, _ in items]
            print(f"  {m:15s} {s:7s} {v:8s}: {len(yrs)} bad -> {yrs}")
            for y, r in items:
                if r != "missing":
                    print(f"      {y}: {r}")
    print(f"\nTotal files to (re)download: {len(bad)}")
    print("=" * 70)
    return bad


# ============================================================================
# Download
# ============================================================================

_tls = threading.local()


def _session() -> requests.Session:
    if not hasattr(_tls, "session"):
        _tls.session = requests.Session()
    return _tls.session


def download_one(model, scenario, variable, year) -> tuple[bool, str]:
    out_file = local_path(model, scenario, variable, year)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_name(out_file.name + ".part")
    url = remote_url(model, scenario, variable, year)

    for attempt in range(1, RETRIES + 1):
        try:
            with _session().get(url, timeout=TIMEOUT, stream=True) as resp:
                if resp.status_code == 404:
                    return False, "404: not available on THREDDS"
                resp.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        fh.write(chunk)
            if tmp.stat().st_size == 0 or not has_nc_signature(tmp):
                raise IOError("downloaded file is not a valid NetCDF")
            tmp.replace(out_file)          # overwrites any corrupt original
            return True, f"{out_file.stat().st_size / 1e6:.1f} MB"
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            if attempt == RETRIES:
                return False, str(e)
            time.sleep(5 * attempt)
    return False, "unreachable"


# ============================================================================
# Main
# ============================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="scan only; download nothing")
    ap.add_argument("--models", nargs="+", default=ACTIVE_MODELS)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--years", nargs=2, type=int, default=list(YEAR_RANGE), metavar=("START", "END"))
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="parallel downloads")
    ap.add_argument("--full-check", action="store_true", help="also open every file with xarray (slow)")
    args = ap.parse_args()

    years = list(range(args.years[0], args.years[1] + 1))
    bad = scan(args.models, args.scenarios, years, args.full_check)

    if not bad:
        print("\nNothing to do.")
        return
    if args.dry_run:
        print("\n--dry-run: nothing downloaded or deleted. Re-run without --dry-run to fetch these files.")
        return

    print(f"\nDownloading {len(bad)} file(s), {args.workers} at a time...\n")
    t0 = time.time()
    succeeded, failed = 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, m, s, v, y): (m, s, v, y) for m, s, v, y, _ in bad}
        for i, fut in enumerate(as_completed(futures), 1):
            m, s, v, y = futures[fut]
            ok, msg = fut.result()
            print(f"  [{i}/{len(bad)}] {'✔' if ok else '✗'} {m} {s} {v} {y}  {msg}")
            if ok:
                succeeded += 1
            else:
                failed.append((m, s, v, y, msg))

    print("\n" + "=" * 70)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. {succeeded}/{len(bad)} succeeded.")
    if failed:
        print(f"\n{len(failed)} file(s) still missing / unavailable:")
        for m, s, v, y, msg in failed:
            print(f"  {m:15s} {s:7s} {v:8s} {y}  [{msg}]")
    print("\nNEXT STEPS:")
    print("  1. collate_NASA_nc_files.py        -> rebuild Combined/")
    print("  2. calculating_wbgt_thermofeel.py")
    print("  3. cmip6_wbgt_facility_projection.py, then model_rankings.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
