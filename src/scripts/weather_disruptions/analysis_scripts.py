"""
Compare all the draws of a climate_disruption_wbgt batch job.

For each draw, across its runs:
  - HSIs delayed and cancelled by WeatherDisruptions (with a monthly plot)
  - HSIs that ran and HSIs that never ran (HealthSystem)
  - deaths and DALYs
Each disrupted draw is also compared with the no_disruption draw run by run. Run k of every draw
resumes from the same pickle (draw 0, run k, of the suspend job), so the runs are paired.

It also checks that the HSIs disrupted match the WeatherDisruptions table. Each time an HSI is checked,
it is disrupted with probability min(table probability for its facility, month and service x
scale_factor_prob_disruption, 1), so the expected number disrupted is that probability summed over the
checks. The table is rebuilt here with the WeatherDisruptions module for each draw's SSP and tier, so
run this from the TLOmodel root on the same commit as the batch job. This tests TLO's sampling against
its own table; it can't tell whether the table is right (compare the table with the fit for that:
check_wbgt_build_against_model.py).

Usage (after `tlo batch-download <job_id>`):
    python src/scripts/weather_disruptions/analysis_compare_draws.py \
        outputs/<username>/climate_disruption_wbgt-2026-12-04T094022Z

Options:
    --draws 0 1 2 3              only use these draws, e.g. to leave out a draw whose runs failed
    --first-year / --last-year   years to sum over (default 2026-2027, the 2028 test)
    --suspend-results-folder     folder of the suspend job. If given, results are scaled to the real
                                 population. Resumed logs don't contain the scaling factor (it is
                                 logged when the population is initialised), so it is read from there.

Outputs (written into the results folder, all starting "compare_draws_"):
    compare_draws_summary.csv                  totals per draw (median and 95% interval across runs)
    compare_draws_difference_vs_<comparator>.csv  paired differences from the no_disruption draw
    compare_draws_*_by_*.csv                   differences by treatment area / cause
    compare_draws_*_vs_table_*.csv             disruptions observed vs expected from the table, by month
                                               and by service (with z = (observed - expected) / sqrt(expected))
    compare_draws_*.png                        plots
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from tlo import logging
from tlo.analysis.utils import compute_summary_statistics, load_pickled_dataframes
from tlo.methods.weather_disruptions import WeatherDisruptions

COMPARATOR_DRAW_NAME = "no_disruption"

# logs every run needs for this script
REQUIRED_LOGS = [
    "tlo.methods.weather_disruptions.summary",
    "tlo.methods.healthsystem.summary",
    "tlo.methods.demography",
    "tlo.methods.healthburden",
]

# colour per scenario (add a line here if a new scenario is added to the scenario file)
SCENARIO_COLOURS = {
    "best_case": "#257de0",
    "baseline": "#f47230",
    "worst_case": "#00b894",
}

# for the heatmap: fewer HSIs (orange) - no change (grey) - more HSIs (blue)
DIVERGING_CMAP = LinearSegmentedColormap.from_list("fewer_more", ["#f47230", "#e8e8e8", "#257de0"])

# as in the scenario's modules(): constructor arguments, so they are not in the draws json
WEATHER_MODULE_ARGUMENTS = {"weather_event": "wbgt", "year_effective_climate_disruptions": 2026}


def build_disruption_table(resourcefilepath, weather_params):
    """The WeatherDisruptions table (not scaled) for one draw, and its TREATMENT_ID -> service mapping."""
    module = WeatherDisruptions(**WEATHER_MODULE_ARGUMENTS)
    module.read_parameters(resourcefilepath)
    module.parameters.update(weather_params)  # as the draw's parameters were applied on resume
    module._read_wbgt_inputs(resourcefilepath)
    module.build_disruption_probabilities()
    table = module.parameters["projected_weather_disruptions"]
    table = table[["RealFacility_ID", "service", "year", "month", "disruption"]].rename(
        columns={"RealFacility_ID": "facility"})
    return table, dict(module._treatment_to_service)


def get_counts_by_facility_treatment(log):
    """One row per month, facility and TREATMENT_ID: HSIs checked, delayed and cancelled.
    checked_unique counts each HSI once; checked also counts every re-check of the same HSI (e.g. when it is
    rescheduled after a delay, or re-run the next day because consumables were not available)."""
    rows = []
    for _, r in log.iterrows():
        # rows are logged on the 1st of each month and hold the counts since the 1st of the month before
        # (so checks made on the 1st itself are counted in the month before: a small mismatch at month ends)
        month_end = pd.Timestamp(r["date"]) - pd.Timedelta(days=1)
        checked = r["hsi_checked_by_facility_treatment"]
        for key in list(r["delayed_by_facility_treatment"]) + list(r["cancelled_by_facility_treatment"]):
            if key not in checked:
                raise ValueError(f"{key} was disrupted on {r['date']} but never checked")
        for key, n_checked in checked.items():
            facility, treatment = key.rsplit("|", 1)
            rows.append({
                "year": month_end.year,
                "month": month_end.month,
                "facility": facility,
                "treatment": treatment,
                "checked": n_checked,
                "checked_unique": r["hsi_checked_unique_by_facility_treatment"].get(key, 0),
                "delayed": r["delayed_by_facility_treatment"].get(key, 0),
                "cancelled": r["cancelled_by_facility_treatment"].get(key, 0),
            })
    return pd.DataFrame(rows, columns=["year", "month", "facility", "treatment", "checked", "checked_unique",
                                       "delayed", "cancelled"])


def apply(results_folder: Path, output_folder: Path, resourcefilepath: Path = None,
          draws=None, first_year=2026, last_year=2027, suspend_results_folder: Path = None):

    # ---------------------------------------------------------------------------------------------
    # Which draws were run (read from the draws json that batch-submit puts in the job folder)
    # ---------------------------------------------------------------------------------------------
    draws_json_files = list(results_folder.glob("*_draws.json"))
    if len(draws_json_files) != 1:
        raise FileNotFoundError(f"Expected one *_draws.json in {results_folder}, found {draws_json_files}")
    with open(draws_json_files[0]) as f:
        run_config = json.load(f)

    draw_names = {}
    draw_params = {}
    for d in run_config["draws"]:
        draw_names[d["draw_number"]] = d["draw_name"]
        draw_params[d["draw_number"]] = d["parameters"].get("WeatherDisruptions", {})
    runs = list(range(run_config["runs_per_draw"]))

    if draws is None:
        draws = sorted(draw_names)
    for draw in draws:
        if draw not in draw_names:
            raise ValueError(f"Draw {draw} is not in {draws_json_files[0].name}")

    comparator = [d for d in draws if draw_names[d] == COMPARATOR_DRAW_NAME]
    if len(comparator) != 1:
        raise ValueError(f"Need exactly one '{COMPARATOR_DRAW_NAME}' draw among draws {draws}, found {comparator}")
    comparator = comparator[0]
    disrupted_draws = [d for d in draws if d != comparator]

    # scenario, SSP and tier of each disrupted draw, e.g. "best_case", "ssp126", "lowest"
    draw_scenario = {}
    draw_ssp_tier = {}
    for draw in disrupted_draws:
        ssp = draw_params[draw]["climate_ssp"]
        tier = draw_params[draw]["climate_model_ensemble_model"]
        draw_ssp_tier[draw] = f"{ssp} {tier}"
        draw_scenario[draw] = draw_names[draw].replace(f"_{ssp}_{tier}", "")

    print(f"Comparator: draw {comparator} ({COMPARATOR_DRAW_NAME})")
    for draw in disrupted_draws:
        print(f"Draw {draw}: {draw_names[draw]}")

    # ---------------------------------------------------------------------------------------------
    # Fail now if any run has no logs. A failed Azure task still shows as 'completed', and
    # tlo's extract_results drops failed runs silently.
    # ---------------------------------------------------------------------------------------------
    missing = []
    for draw in draws:
        for run in runs:
            folder = results_folder / str(draw) / str(run)
            if not folder.is_dir():
                missing.append(f"  draw {draw} ({draw_names[draw]}) run {run}: folder not downloaded")
                continue
            not_found = [name for name in REQUIRED_LOGS if not (folder / f"{name}.pickle").exists()]
            if not_found:
                if list(folder.glob("*.log.gz")) or list(folder.glob("*.log")):
                    reason = "log file is there but no pickles (parse it with `tlo parse-log`)"
                else:
                    reason = "no log file (the run failed: see stderr.txt.gz)"
                missing.append(f"  draw {draw} ({draw_names[draw]}) run {run}: {reason}; "
                               f"missing {', '.join(not_found)}")
    if missing:
        raise FileNotFoundError(
            "Some runs have no logs:\n" + "\n".join(missing)
            + "\nRerun with --draws to leave out draws that failed."
        )

    # ---------------------------------------------------------------------------------------------
    # Scaling factor for each run (taken from the suspend job, see docstring)
    # ---------------------------------------------------------------------------------------------
    scaling = {}
    for run in runs:
        if suspend_results_folder is None:
            scaling[run] = 1.0
        else:
            # every draw's run k resumed from draw 0, run k of the suspend job
            pickle_path = suspend_results_folder / "0" / str(run) / "tlo.methods.population.pickle"
            if not pickle_path.exists():
                raise FileNotFoundError(f"{pickle_path} not found: has the suspend job been downloaded "
                                        f"(tlo batch-download {suspend_results_folder.name})?")
            log = load_pickled_dataframes(suspend_results_folder, 0, run, "tlo.methods.population")
            scaling[run] = log["tlo.methods.population"]["scaling_factor"]["scaling_factor"].values[0]
    if suspend_results_folder is None:
        units = "(model population, not scaled)"
    else:
        units = "(scaled to Malawi population)"

    # ---------------------------------------------------------------------------------------------
    # Helper functions
    # ---------------------------------------------------------------------------------------------
    years = list(range(first_year, last_year + 1))

    def check_all_years_logged(years_in_log, key):
        not_logged = [y for y in years if y not in set(years_in_log)]
        if not_logged:
            raise ValueError(f"'{key}' has no rows for years {not_logged}: is the year range right?")

    def extract(module, key, generate_series, do_scaling=True):
        """Like tlo's extract_results, but only for the chosen draws and it fails if a log is missing.
        Returns a dataframe with columns (draw, run)."""
        results = {}
        for draw in draws:
            for run in runs:
                log = load_pickled_dataframes(results_folder, draw, run, module)[module][key]
                series = generate_series(log)
                if do_scaling:
                    series = series * scaling[run]
                results[(draw, run)] = series
        results = pd.concat(results, axis=1)
        results.columns.names = ["draw", "run"]
        return results

    def difference_from_comparator(results, percent=False):
        """Each run of each disrupted draw minus the same run of the comparator draw."""
        differences = {}
        for draw in disrupted_draws:
            for run in runs:
                diff = results[(draw, run)] - results[(comparator, run)]
                if percent:
                    # undefined where the comparator has none, so left as NaN
                    diff = 100 * diff / results[(comparator, run)].where(results[(comparator, run)] > 0)
                differences[(draw, run)] = diff
        differences = pd.concat(differences, axis=1)
        differences.columns.names = ["draw", "run"]
        return differences

    def tidy_number_axis(axis):
        # few ticks, with thousands separators (no '1e6' offsets)
        axis.set_major_locator(MaxNLocator(4))
        axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    def summarise(results):
        """Median and 95% interval across runs, for each draw."""
        return compute_summary_statistics(results, central_measure="median")

    # -- generate_series functions (one row of the result per item in the returned series) --

    def get_weather_counts(_df):
        """HSIs checked, delayed and cancelled by WeatherDisruptions in the target years."""
        # rows are logged on the 1st of each month and hold the counts for the month before
        month_end = pd.to_datetime(_df["date"]) - pd.Timedelta(days=1)
        return _df.loc[month_end.dt.year.isin(years), ["hsi_checked", "delayed", "cancelled"]].sum()

    def get_weather_disrupted_by_month(_df):
        """Delayed + cancelled HSIs, by month."""
        month = (pd.to_datetime(_df["date"]) - pd.Timedelta(days=1)).dt.to_period("M")
        disrupted = pd.Series((_df["delayed"] + _df["cancelled"]).values, index=month.values)
        return disrupted.loc[disrupted.index.year.isin(years)]

    def get_hsi_counts_by_treatment_area(_df):
        """HSIs by treatment area (first part of TREATMENT_ID, e.g. 'Hiv*') in the target years."""
        log_year = pd.to_datetime(_df["date"]).dt.year
        check_all_years_logged(log_year, "HSI_Event / Never_ran_HSI_Event")
        counts = _df.loc[log_year.isin(years), "TREATMENT_ID"].apply(pd.Series).sum()
        area = counts.index.map(lambda x: x.split("_")[0] + "*")
        return counts.groupby(area).sum()

    def get_deaths_by_label(_df):
        """Deaths by cause label in the target years."""
        in_years = pd.to_datetime(_df["date"]).dt.year.isin(years)
        return _df.loc[in_years].groupby("label").size()

    def get_dalys_by_label(_df):
        """DALYs (stacked: YLL in the year of death) by cause label in the target years."""
        check_all_years_logged(_df["year"], "dalys_stacked")
        return _df.loc[_df["year"].isin(years)].drop(columns=["date", "sex", "age_range", "year"]).sum()

    # ---------------------------------------------------------------------------------------------
    # Extract results
    # ---------------------------------------------------------------------------------------------
    # The monthly counters are reset after each monthly log, so the last month of the run is only in
    # 'weather_disruptions_final' (logged at the end of the simulation). Add it to the monthly rows.
    weather = (
        extract("tlo.methods.weather_disruptions.summary", "weather_disruptions_monthly", get_weather_counts)
        + extract("tlo.methods.weather_disruptions.summary", "weather_disruptions_final", get_weather_counts)
    )
    weather_by_month = extract(
        "tlo.methods.weather_disruptions.summary", "weather_disruptions_monthly", get_weather_disrupted_by_month
    ).add(
        extract("tlo.methods.weather_disruptions.summary", "weather_disruptions_final",
                get_weather_disrupted_by_month),
        fill_value=0,
    )

    # a treatment area / cause with no HSIs or deaths in a run genuinely has zero
    hsis_ran = extract("tlo.methods.healthsystem.summary", "HSI_Event",
                       get_hsi_counts_by_treatment_area).fillna(0)
    hsis_never_ran = extract("tlo.methods.healthsystem.summary", "Never_ran_HSI_Event",
                             get_hsi_counts_by_treatment_area).fillna(0)
    deaths = extract("tlo.methods.demography", "death", get_deaths_by_label).fillna(0)
    dalys = extract("tlo.methods.healthburden", "dalys_stacked", get_dalys_by_label).fillna(0)

    # one row per measure, columns (draw, run)
    totals = pd.DataFrame({
        "hsis_checked_for_weather": weather.loc["hsi_checked"],
        "hsis_delayed_by_weather": weather.loc["delayed"],
        "hsis_cancelled_by_weather": weather.loc["cancelled"],
        "hsis_ran": hsis_ran.sum(),
        "hsis_never_ran": hsis_never_ran.sum(),
        "deaths": deaths.sum(),
        "dalys": dalys.sum(),
    }).T
    # proportion is not scaled (scaling cancels out)
    totals.loc["percent_of_checked_hsis_disrupted"] = (
        100 * (totals.loc["hsis_delayed_by_weather"] + totals.loc["hsis_cancelled_by_weather"])
        / totals.loc["hsis_checked_for_weather"]
    )

    # ---------------------------------------------------------------------------------------------
    # Tables
    # ---------------------------------------------------------------------------------------------
    file_stub = f"compare_draws_{first_year}_{last_year}"

    def write_table(summary, name):
        # one row per draw/item, columns lower/central/upper, with draw names
        table = summary.stack("draw").reset_index()
        table.insert(table.columns.get_loc("draw") + 1, "draw_name", table["draw"].map(draw_names))
        table.to_csv(output_folder / f"{file_stub}_{name}.csv", index=False)

    totals_summary = summarise(totals)
    write_table(totals_summary.rename_axis("measure"), "summary")

    measures_to_compare = ["hsis_ran", "hsis_never_ran", "deaths", "dalys"]
    totals_difference = difference_from_comparator(totals.loc[measures_to_compare])
    totals_percent_difference = difference_from_comparator(totals.loc[measures_to_compare], percent=True)
    write_table(summarise(totals_difference).rename_axis("measure"), f"difference_vs_{COMPARATOR_DRAW_NAME}")
    write_table(summarise(totals_percent_difference).rename_axis("measure"),
                f"percent_difference_vs_{COMPARATOR_DRAW_NAME}")

    hsis_ran_percent_difference = summarise(difference_from_comparator(hsis_ran, percent=True))
    write_table(hsis_ran_percent_difference.rename_axis("treatment_area"),
                "hsis_ran_percent_difference_by_treatment_area")
    write_table(summarise(difference_from_comparator(hsis_never_ran)).rename_axis("treatment_area"),
                "hsis_never_ran_difference_by_treatment_area")
    write_table(summarise(difference_from_comparator(deaths)).rename_axis("cause"), "deaths_difference_by_cause")
    write_table(summarise(difference_from_comparator(dalys)).rename_axis("cause"), "dalys_difference_by_cause")

    # ---------------------------------------------------------------------------------------------
    # Plot 1: HSIs delayed and cancelled by weather, per disrupted draw
    # ---------------------------------------------------------------------------------------------
    y = np.arange(len(disrupted_draws))
    bar_height = 0.38
    fig, ax = plt.subplots(figsize=(8, 1.5 + 0.45 * len(disrupted_draws)))
    for i, (measure, label, colour) in enumerate([
        ("hsis_delayed_by_weather", "Delayed", "#257de0"),
        ("hsis_cancelled_by_weather", "Cancelled", "#f47230"),
    ]):
        central = [totals_summary.loc[measure, (d, "central")] for d in disrupted_draws]
        lower = [totals_summary.loc[measure, (d, "lower")] for d in disrupted_draws]
        upper = [totals_summary.loc[measure, (d, "upper")] for d in disrupted_draws]
        errors = [np.subtract(central, lower), np.subtract(upper, central)]
        ax.barh(y + (i - 0.5) * bar_height, central, height=bar_height - 0.04, color=colour, label=label,
                xerr=errors, error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#444444"})
    ax.set_yticks(y)
    ax.set_yticklabels([draw_names[d] for d in disrupted_draws])
    ax.invert_yaxis()
    tidy_number_axis(ax.xaxis)
    ax.set_xlabel(f"HSIs, {first_year}-{last_year} {units}")
    ax.set_title("HSIs disrupted by weather (median and 95% interval across runs)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_folder / f"{file_stub}_disrupted_hsis.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------------------------------------
    # Plot 2: delayed + cancelled HSIs by month, one panel per SSP and tier
    # ---------------------------------------------------------------------------------------------
    panels = sorted(set(draw_ssp_tier.values()))
    n_cols = min(3, len(panels))
    n_rows = int(np.ceil(len(panels) / n_cols))
    monthly_median = summarise(weather_by_month)
    months = monthly_median.index.to_timestamp()

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(max(7, 4.5 * n_cols), 1 + 3.2 * n_rows), sharey=True,
                             squeeze=False)
    for i, panel in enumerate(panels):
        ax = axes.flat[i]
        for draw in disrupted_draws:
            if draw_ssp_tier[draw] != panel:
                continue
            colour = SCENARIO_COLOURS[draw_scenario[draw]]
            ax.fill_between(months, monthly_median[(draw, "lower")], monthly_median[(draw, "upper")],
                            color=colour, alpha=0.15, linewidth=0)
            ax.plot(months, monthly_median[(draw, "central")], color=colour, linewidth=2,
                    label=draw_scenario[draw])
        ax.set_title(panel)
        ax.set_ylim(bottom=0)
        tidy_number_axis(ax.yaxis)
        ax.tick_params(axis="x", labelrotation=45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"HSIs per month\n{units}")
    fig.suptitle("HSIs delayed + cancelled by weather\n(median and 95% interval across runs)")
    fig.tight_layout()
    fig.savefig(output_folder / f"{file_stub}_disrupted_hsis_by_month.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------------------------------------
    # Plot 3: paired difference from the no_disruption draw
    # ---------------------------------------------------------------------------------------------
    difference_summary = summarise(totals_difference)
    titles = {
        "hsis_ran": "HSIs that ran",
        "hsis_never_ran": "HSIs that never ran",
        "deaths": "Deaths",
        "dalys": "DALYs",
    }
    fig, axes = plt.subplots(1, len(measures_to_compare), sharey=True,
                             figsize=(3.6 * len(measures_to_compare), 1.5 + 0.4 * len(disrupted_draws)))
    for ax, measure in zip(axes, measures_to_compare):
        central = [difference_summary.loc[measure, (d, "central")] for d in disrupted_draws]
        lower = [difference_summary.loc[measure, (d, "lower")] for d in disrupted_draws]
        upper = [difference_summary.loc[measure, (d, "upper")] for d in disrupted_draws]
        errors = [np.subtract(central, lower), np.subtract(upper, central)]
        colours = [SCENARIO_COLOURS[draw_scenario[d]] for d in disrupted_draws]
        ax.barh(y, central, height=0.7, color=colours, xerr=errors,
                error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#444444"})
        ax.axvline(0, color="#666666", linewidth=0.8)
        tidy_number_axis(ax.xaxis)
        ax.set_title(titles[measure])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([draw_names[d] for d in disrupted_draws])
    axes[0].invert_yaxis()
    fig.supxlabel(f"Difference from {COMPARATOR_DRAW_NAME}, {first_year}-{last_year} {units}")
    fig.suptitle(f"Difference from {COMPARATOR_DRAW_NAME}, same run (median and 95% interval across runs)")
    fig.tight_layout()
    fig.savefig(output_folder / f"{file_stub}_difference_vs_{COMPARATOR_DRAW_NAME}.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------------------------------------
    # Plot 4: % difference in HSIs that ran, by treatment area (heatmap)
    # ---------------------------------------------------------------------------------------------
    heat = pd.DataFrame({d: hsis_ran_percent_difference[(d, "central")] for d in disrupted_draws})
    heat = heat.sort_index()
    limit = np.nanmax(np.abs(heat.values))
    if not limit > 0:
        limit = 1.0  # all zero: still draw the map
    fig, ax = plt.subplots(figsize=(max(7, 3 + 0.55 * len(disrupted_draws)), 2.5 + 0.28 * len(heat)))
    cmap = DIVERGING_CMAP.copy()
    cmap.set_bad("white")  # treatment areas with no HSIs in the comparator
    image = ax.imshow(np.ma.masked_invalid(heat.values), cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(disrupted_draws)))
    ax.set_xticklabels([draw_names[d] for d in disrupted_draws], rotation=60, ha="right")
    ax.set_yticks(range(len(heat)))
    ax.set_yticklabels(heat.index)
    fig.colorbar(image, ax=ax, label=f"% difference vs {COMPARATOR_DRAW_NAME} (median)")
    ax.set_title(f"HSIs that ran, by treatment area\n{first_year}-{last_year}")
    fig.tight_layout()
    fig.savefig(output_folder / f"{file_stub}_hsis_ran_by_treatment_area.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------------------------------------
    # Plot 5: disruptions in TLO vs expected from the WeatherDisruptions table
    # (counts here are not scaled: they are compared with each other)
    # ---------------------------------------------------------------------------------------------
    logging.getLogger("tlo.methods.weather_disruptions").setLevel(logging.CRITICAL)  # quieten table build

    tables = {}  # one per SSP and tier (best/baseline/worst only differ by the scale factor)
    vs_table_by_month = {}  # (draw, run) -> checked, delayed, cancelled, observed, expected by month
    vs_table_by_service = []
    for draw in disrupted_draws:
        params = draw_params[draw]
        ssp_tier = (params["climate_ssp"], params["climate_model_ensemble_model"])
        if ssp_tier not in tables:
            print(f"Building disruption table for {ssp_tier[0]} {ssp_tier[1]}")
            tables[ssp_tier] = build_disruption_table(resourcefilepath, params)
        table, treatment_to_service = tables[ssp_tier]

        for run in runs:
            logs = load_pickled_dataframes(
                results_folder, draw, run, "tlo.methods.weather_disruptions.summary"
            )["tlo.methods.weather_disruptions.summary"]
            counts = get_counts_by_facility_treatment(pd.concat([
                logs["weather_disruptions_monthly_by_facility_treatment"],
                logs["weather_disruptions_final_by_facility_treatment"],  # the last month (see above)
            ]))
            counts = counts.loc[counts["year"].isin(years)]

            counts["service"] = counts["treatment"].map(treatment_to_service)
            if counts["service"].isna().any():
                raise ValueError(f"TREATMENT_IDs not in the service mapping: "
                                 f"{sorted(counts.loc[counts['service'].isna(), 'treatment'].unique())}")
            counts = counts.merge(table, on=["facility", "service", "year", "month"], how="left")
            if counts["disruption"].isna().any():
                raise ValueError(f"draw {draw} run {run}: {counts['disruption'].isna().sum()} facility-months "
                                 f"were checked but are not in the table")

            counts["expected"] = counts["checked"] * np.minimum(
                counts["disruption"] * params["scale_factor_prob_disruption"], 1.0)
            counts["observed"] = counts["delayed"] + counts["cancelled"]
            columns = ["checked", "checked_unique", "delayed", "cancelled", "observed", "expected"]
            vs_table_by_month[(draw, run)] = counts.groupby(["year", "month"])[columns].sum()
            service_totals = counts.groupby("service")[columns].sum().reset_index()
            service_totals.insert(0, "draw", draw)
            vs_table_by_service.append(service_totals)

    # by service, summed over runs and months
    vs_table_by_service = pd.concat(vs_table_by_service).groupby(["draw", "service"]).sum().reset_index()
    vs_table_by_service.insert(1, "draw_name", vs_table_by_service["draw"].map(draw_names))
    vs_table_by_service["checks_per_hsi"] = vs_table_by_service["checked"] / vs_table_by_service["checked_unique"]
    vs_table_by_service["observed_over_expected"] = vs_table_by_service["observed"] / vs_table_by_service["expected"]
    vs_table_by_service["z"] = (
        (vs_table_by_service["observed"] - vs_table_by_service["expected"]) / np.sqrt(vs_table_by_service["expected"])
    )
    vs_table_by_service.to_csv(output_folder / f"{file_stub}_vs_table_by_service.csv", index=False)
    print("\nDisruptions observed vs expected from the table (summed over runs and months); "
          "|z| much above 3 is a problem:")
    print(vs_table_by_service[["draw_name", "service", "checked", "checked_unique", "checks_per_hsi", "observed",
                               "expected", "observed_over_expected", "z"]]
          .round({"checks_per_hsi": 2, "expected": 1, "observed_over_expected": 3, "z": 1}).to_string(index=False))

    # by month: % of checked HSIs disrupted, median across runs
    vs_table_monthly = []
    for draw in disrupted_draws:
        percent = {}
        for name in ["delayed", "cancelled", "observed", "expected"]:
            per_run = pd.DataFrame({
                run: 100 * vs_table_by_month[(draw, run)][name] / vs_table_by_month[(draw, run)]["checked"]
                for run in runs
            })
            percent[name] = per_run.median(axis=1)
            if name == "observed":
                percent["observed_lowest_run"] = per_run.min(axis=1)
                percent["observed_highest_run"] = per_run.max(axis=1)
        percent = pd.DataFrame(percent).reset_index()
        percent.insert(0, "draw_name", draw_names[draw])
        percent.insert(0, "draw", draw)
        vs_table_monthly.append(percent)
    vs_table_monthly = pd.concat(vs_table_monthly)
    vs_table_monthly.to_csv(output_folder / f"{file_stub}_vs_table_by_month.csv", index=False)
    vs_table_monthly["date"] = pd.to_datetime(dict(year=vs_table_monthly["year"], month=vs_table_monthly["month"],
                                                   day=1))

    n_cols = min(3, len(disrupted_draws))
    n_rows = int(np.ceil(len(disrupted_draws) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 1 + 3.6 * n_rows), squeeze=False)
    for ax, draw in zip(axes.flat, disrupted_draws):
        d = vs_table_monthly.loc[vs_table_monthly["draw"] == draw]
        ax.fill_between(d["date"], d["observed_lowest_run"], d["observed_highest_run"],
                        color="#257de0", alpha=0.15, linewidth=0)
        ax.plot(d["date"], d["observed"], color="#257de0", linewidth=2.5, label="Total disrupted (TLO)")
        ax.plot(d["date"], d["delayed"], color="#f47230", linewidth=1.2, label="Delayed (TLO)")
        ax.plot(d["date"], d["cancelled"], color="#00b894", linewidth=1.2, label="Cancelled (TLO)")
        ax.plot(d["date"], d["expected"], color="#333333", linewidth=1.5, linestyle="--",
                label="Expected from table")
        ax.set_title(draw_names[draw], fontweight="bold")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(axis="x", labelrotation=45)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(disrupted_draws):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of checked HSIs disrupted")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Disruption rate: TLO vs WeatherDisruptions table\n"
                 "(median across runs; band = lowest to highest run)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_folder / f"{file_stub}_vs_table.png", dpi=200)
    plt.close(fig)

    print(f"Written to {output_folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results_folder", type=Path)
    parser.add_argument("--draws", type=int, nargs="+", default=None)
    parser.add_argument("--first-year", type=int, default=2026)
    parser.add_argument("--last-year", type=int, default=2027)
    parser.add_argument("--suspend-results-folder", type=Path, default=None)
    args = parser.parse_args()

    apply(
        results_folder=args.results_folder,
        output_folder=args.results_folder,
        resourcefilepath=Path("./resources"),
        draws=args.draws,
        first_year=args.first_year,
        last_year=args.last_year,
        suspend_results_folder=args.suspend_results_folder,
    )
