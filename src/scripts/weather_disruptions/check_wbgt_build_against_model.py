"""Check that the WeatherDisruptions WBGT driver reproduces the fitted two-model predictions.

Compares TLO's per facility-month predictions with projection_facility_*.csv written by the WBGT
fitting script (model_of_wbgt_dhis2_two_model_splines_optimized.py). Run from the TLOmodel root
after each refit / re-export:

    python src/scripts/climate_change_heat/check_wbgt_build_against_fit.py <fit OUT_DIR>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tlo.methods.weather_disruptions import WeatherDisruptions

FIT_OUT_DIR = Path(sys.argv[1])
SSP = "ssp245"
TIER = "median"
SERVICES = {  # TLO service label -> fitted indicator
    "OPD": "opd_attendance",
    "ANC": "anc_total_visits",
    "PNC": "pnc_within_2wks",
    "FP": "fp_total_clients",
    "CervicalScreening": "cervical_screening_total",
}
FIT_FILE = "projection_facility_{indicator}_{ssp}_{tier}_wbgt5x_day_with_lags.csv"

for service, indicator in SERVICES.items():
    wd = WeatherDisruptions(
        weather_event="wbgt", climate_ssp=SSP, climate_model_ensemble_model=TIER,
        wbgt_service_indicators={service: indicator},
    )
    wd.read_parameters(Path("resources"))
    wd.read_parameters(Path("resources"))
    wd.parameters["wbgt_exposure_data"] = pd.read_csv(   # same climate input the fit's projections used
        f"/Users/rachelmurray-watson/Documents/Heat_data/Thermofeel_WBGT/Indices/"
        f"wbgt_extreme_indices_facility_{TIER}_{SSP}.csv",
        parse_dates=["date"],
    )
    wd.build_disruption_probabilities()
    wd.build_disruption_probabilities()
    t = wd.parameters["projected_weather_disruptions"]
    t = t[t["service"] == service]

    fit = pd.read_csv(FIT_OUT_DIR / FIT_FILE.format(indicator=indicator, ssp=SSP, tier=TIER))
    fit["facility"] = fit["facility"].astype(str)
    cmp = t.merge(fit, left_on=["RealFacility_ID", "year", "month"], right_on=["facility", "year", "month"])
    assert len(cmp) > 0, f"{service}: no facility-months in common"

    rel_b = (cmp["pred_baseline"] / cmp["mu_b"] - 1).abs()
    rel_w = (cmp["pred_weather"] / cmp["mu_a"] - 1).abs()
    print(f"{service:<18} n={len(cmp):>7,}  max rel diff: baseline {rel_b.max():.2e}, wbgt {rel_w.max():.2e}")
    # 1. per-facility constant (characteristics/zone) or varies by month (precip/month FE)?
    cmp["log_ratio_b"] = np.log(cmp["pred_baseline"] / cmp["mu_b"])
    spread = cmp.groupby("RealFacility_ID")["log_ratio_b"].agg(["mean", "std"])
    print("within-facility sd of log ratio (median):", spread["std"].median(),
          "| between-facility sd:", spread["mean"].std())

    # 2. TLO's facility characteristics vs the fit's (needs the extra columns in the fit export)
    chars = pd.read_csv("resources/demography/ResourceFile_Facility_Characteristics.csv", index_col=0).T
    print("row labels in TLO file:", list(chars.columns))
    fac = cmp.drop_duplicates("RealFacility_ID").set_index("RealFacility_ID")
    for fit_col, tlo_col in {"A105": "ownership", "Resid": "urban_rural",
                             "A109__Altitude": "altitude", "distance_nearest_clinic": "min_distance_to_clinic"}.items():
        if fit_col in fac.columns:
            both = fac[[fit_col]].join(chars[tlo_col])
            differ = both[both[fit_col].astype(str) != both[tlo_col].astype(str)]
            print(f"{fit_col} vs {tlo_col}: {len(differ)} of {len(both)} facilities differ")
            print(differ.head())
    # 2. which facility-level input differs? (TLO characteristics vs the registry the fit used)
    info = pd.read_csv("/Users/rachelmurray-watson/Documents/Heat_data/Thermofeel_WBGT/Indices/"
                       "facility_info_projection.csv", index_col=0).T
    f = (spread[["mean"]].rename(columns={"mean": "log_ratio"})
         .join(chars[["zone", "urban_rural", "ownership", "altitude", "min_distance_to_clinic"]])
         .join(info[["Zonename", "Resid", "A105", "A109__Altitude", "distance_nearest_clinic"]]))

    for tlo_col, fit_col in [("zone", "Zonename"), ("urban_rural", "Resid"), ("ownership", "A105")]:
        n = (f[tlo_col].astype(str) != f[fit_col].astype(str)).sum()
        print(f"{tlo_col} vs {fit_col}: {n} of {len(f)} facilities differ")
    for tlo_col, fit_col in [("altitude", "A109__Altitude"), ("min_distance_to_clinic", "distance_nearest_clinic")]:
        x_t = pd.to_numeric(f[tlo_col], errors="coerce")
        x_f = pd.to_numeric(f[fit_col], errors="coerce")
        print(f"{tlo_col} vs {fit_col}: median |diff| {(x_t - x_f).abs().median():.4g}, "
              f"median ratio {(x_t / x_f).median():.4g}")

    print(f.loc[["Chinyama Health Centre"]].T)   # worst facility, side by side

    # 3. precipitation inputs
    exp_ = wd.parameters["wbgt_exposure_data"].assign(
        year=lambda d: d["date"].dt.year, month=lambda d: d["date"].dt.month, facility=lambda d: d["facility"].astype(str))
    p = cmp.merge(exp_[["facility", "year", "month", "precip_month"]], on=["facility", "year", "month"],
                  suffixes=("_fit", "_tlo"))
    print("max precip difference:", (p["precip_month_fit"] - p["precip_month_tlo"]).abs().max())
    if rel_b.max() > 1e-6 or rel_w.max() > 1e-3:
        worst = cmp.loc[(rel_b + rel_w).nlargest(10).index]
        print(worst[["RealFacility_ID", "year", "month", "pred_baseline", "mu_b", "pred_weather", "mu_a"]])

    np.testing.assert_allclose(cmp["pred_baseline"], cmp["mu_b"], rtol=1e-6)  # no spline: should be exact
    np.testing.assert_allclose(cmp["pred_weather"], cmp["mu_a"], rtol=1e-3)   # spline via 0.1 degree lookup

print("WBGT build matches the fitted models.")
