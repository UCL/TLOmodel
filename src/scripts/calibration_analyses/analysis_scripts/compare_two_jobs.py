"""
READ ME
=======
Compare the calibration results of TWO jobs of `long_run_all_diseases.py`, and flag the calibration figures in which
they differ significantly.

WHAT IT NEEDS
    Two results folders, each from a job with a single draw and the same number of runs, run with the same seeds
    (and the same population size, so that run i of each job is comparable). The jobs may end in different years:
    only the years simulated by both are compared (see 'YEARS COMPARED' below).
    The .pickle files must exist in every run folder (if a job only has .log.gz files, run rebuild_pickles.py first).
    This file must be in the same folder as the plotting scripts (analysis_scripts/). It does not modify them.

HOW TO RUN (from the TLOmodel root)
    python src/scripts/calibration_analyses/analysis_scripts/compare_two_jobs.py <results_folder_A> <results_folder_B>

    A is the first folder given (the baseline) and B the second. All differences are B - A, and relative differences
    are relative to A.

WHAT IT DOES
    1. For every figure made by `analysis_all_calibration.py`, it extracts the plotted model results from both jobs,
       run by run, with the same code as the plotting scripts. The periods and years used by the plots are taken
       from the plotting scripts as they are (module-level TARGET_PERIODs are imported; settings written inside the
       plotting code, e.g. the period of the deaths/DALYs plots, are read from the script text), and figures for
       years that were not simulated are skipped, as in the plots.
    2. Every data point of a figure is compared on its own (e.g. one year, one sex and age-group, one cause, one
       appointment type). Nothing is averaged across data points. Because the jobs share seeds, run i of A is paired
       with run i of B; for each data point it computes the 5 per-run differences (B - A) and reports:
           mean A, mean B         average of the data point across the runs of each job
           mean difference        average of the per-run differences, with its 95% confidence interval
           relative difference    mean difference / |mean A|  ('inf' = zero in A but not in B)
           runs with same sign    how many runs changed in the same direction (e.g. 5/5)
           p, q                   paired t-test of "mean difference = 0", and the p-value corrected for the number of
                                  data points in the figure (Benjamini-Hochberg)
       Figures of counts also get a __TOTAL__ data point: the sum of all data points of the figure.
    3. A data point is SIGNIFICANT when q < 0.05; a figure is FLAGGED when at least one data point is significant.
       There is no threshold on the size of the difference unless --min-rel-diff is given.
    4. Figures are RANKED by severity: flagged figures first, ordered by the largest |relative difference| among their
       significant data points (then by the fraction of data points that differ); then the figures that are not
       flagged, closest to being flagged first; then any figures that could not be compared (with the reason).
    5. Values are reported on the scale of the plot's axis, with the unit stated (e.g. "DALYs per year, average over
       2015-2019 (thousands)", "% of all Deaths"). Relative differences, p and q do not depend on this scaling.

YEARS COMPARED
    Only the years simulated by BOTH jobs (in every run) are compared; the years found are printed and shown in the
    report, e.g. "2010-2019 (job B also has 2020-2030, not compared)". A five-year period is used only if both jobs
    simulated all of it. Figures for years outside the common years are skipped (as the plots skip years that were not
    simulated), and figures for a fixed period (e.g. deaths/DALYs by cause, 2015-2019) are listed as "not compared"
    if that period is not fully covered. The years simulated are those in the population log (logged on 1 January);
    this assumes the runs end on 1 January (e.g. end_date = Date(2020, 1, 1) simulates up to the end of 2019).
    When the jobs end in different years, first check with an identical model that the shorter run follows the same
    path as the longer one up to its end: comparing the two should give no flagged figure.

OUTPUTS (in --output-folder, default outputs/comparison_<A>_vs_<B>)
    comparison_report.html   ranked table of all figures (flagged ones in red, not compared in grey), and for each
                             flagged figure the list of its significant data points
    comparison_summary.csv   one row per figure: rank, number of data points tested and significant, flag, largest
                             significant changes (with mean A and mean B) and unit
    comparison_details.csv   one row per data point of every figure: mean A, mean B, difference, 95% CI, relative
                             difference, runs with same sign, p, q, significant, unit
    The flagged figures are also listed in the terminal.

OPTIONS
    --output-folder DIR      where to write the outputs
    --only 1 2               only compare the figures of some scripts, by the prefix of the PNG names: 1 = demography,
                             2 = causes of death/DALYs, 3 = HSI descriptions, 4 = appointments vs data,
                             5 = appointment use by HSI
    --skip-consumables       skip the consumables figures (3_Fig6, 3_Table_Of_Frequency...), which are slow
    --alpha 0.05             q-value below which a data point is significant
    --min-rel-diff 0.0       also require |relative difference| >= this (e.g. 0.05 for 5%) for a data point to count
    --test ttest|wilcoxon    paired t-test (default) or Wilcoxon signed-rank test. NB. with 5 runs, the smallest
                             possible two-sided Wilcoxon p-value is 0.0625, so it can never flag at alpha = 0.05.
    --resourcefilepath DIR   the resources folder (default ./resources)

NOTES
    - With paired runs, the test is sensitive: small but consistent differences can be significant. Use
      --min-rel-diff to ignore differences that are too small to matter.
    - Large relative differences on small numbers (e.g. 2 -> 6) rank highly; check mean A and mean B.
    - 3_Fig4 "By_Month" is compared on the all-facilities line only; each facility is compared on its average over the
      period (3_Fig4 "(Average)"). Contraception is compared for every year, not only the plotted ones.
"""
import argparse
import gc
import html
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from tlo.analysis.utils import (
    bin_hsi_event_details,
    get_coarse_appt_type,
    get_scenario_info,
    load_pickled_dataframes,
    make_age_grp_lookup,
    make_calendar_period_lookup,
    make_age_grp_types,
    make_calendar_period_type,
    unflatten_flattened_multi_index_in_logging,
)

# The periods and mappings are imported from the plotting scripts, so the comparison always matches the plots.
from analysis_hsi_descriptions import TARGET_PERIOD as HSI_TARGET_PERIOD  # noqa: E402
from analysis_compare_appt_usage_real_and_simulation import (  # noqa: E402
    TARGET_PERIOD as APPT_TARGET_PERIOD,
    appt_dict,
)
from plot_appt_use_by_hsi import TARGET_PERIOD as HSI_APPT_TARGET_PERIOD  # noqa: E402

from tlo import Date  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Settings of the plots that are not module-level constants in the plotting scripts (they are inside functions or
# written into the plotting code). They are read from the text of the scripts, as they are, so that the comparison
# follows them. If one cannot be found, the value used in master at the time of writing is used, with a warning.
# ---------------------------------------------------------------------------------------------------------------------
_SCRIPTS_DIR = Path(__file__).resolve().parent


def _read_script(name: str) -> str:
    try:
        return (_SCRIPTS_DIR / f"{name}.py").read_text()
    except OSError:
        print(f"WARNING: could not read {name}.py; using default plot settings for it.")
        return ''


def _find(pattern, text, what, default, convert=lambda m: m.group(1)):
    m = re.search(pattern, text, flags=re.MULTILINE)
    if m is None:
        print(f"WARNING: could not find the {what} in the plotting script; using {default!r}.")
        return default
    return convert(m)


_DEMOG_SRC = _read_script('analysis_demography_calibrations')
_COD_SRC = _read_script('analysis_cause_of_death_and_disability_calibrations')

# analysis_demography_calibrations.py
PYRAMID_YEARS = _find(r"^\s*for year in \[([\d,\s]+)\]:", _DEMOG_SRC, 'population-pyramid years',
                      [2010, 2015, 2018, 2029, 2049], lambda m: [int(x) for x in m.group(1).split(',')])
BIRTHS_PLOT_PERIODS = re.findall(r"^\s*'(\d{4}-\d{4})':", _DEMOG_SRC, flags=re.MULTILINE) or [
    '1950-2099', '2010-2029', '2010-2049']
CONTRACEPTION_YEAR = _find(r"^\s*year_of_interest = (\d{4})", _DEMOG_SRC, 'contraception year of interest', 2015,
                           lambda m: int(m.group(1)))
ASFR_FIRST_YEAR = _find(r"slice\((\d{4}), years\[-1\]\)", _DEMOG_SRC, 'first year of the ASFR plot', 2011,
                        lambda m: int(m.group(1)))
ASFR_AVERAGE_PERIOD = _find(r"^\s*_period = '(\d{4}-\d{4})'", _DEMOG_SRC, 'period of the averaged ASFR plot',
                            '2015-2019')
DEATHS_BY_AGE_YEARS = _find(
    r"\((\d{4}) <= int\(cal\.split\('-'\)\[0\]\)\) and \(int\(cal\.split\('-'\)\[1\]\) < (\d{4})\)",
    _DEMOG_SRC, 'periods of the deaths-by-age plots', (2010, 2030), lambda m: (int(m.group(1)), int(m.group(2))))

# analysis_cause_of_death_and_disability_calibrations.py
COD_GRAPHS = re.findall(r"^[ \t]*make_std_graphs\(what='(\w+)', period='(\d{4}-\d{4})'\)", _COD_SRC,
                        flags=re.MULTILINE) or [('DALYs', '2015-2019'), ('Deaths', '2015-2019')]
COD_TARGET_PERIOD = _find(
    r"TARGET_PERIOD = \(Date\((\d+), (\d+), (\d+)\), Date\((\d+), (\d+), (\d+)\)\)", _COD_SRC,
    'target period of the DALYs-by-wealth plot', (Date(2015, 1, 1), Date(2019, 12, 31)),
    lambda m: (Date(*map(int, m.group(1, 2, 3))), Date(*map(int, m.group(4, 5, 6)))))
WEALTH_PLOT_NAME = _find(r"name_of_plot = '(DALYS by Wealth and Cause[^']*)'", _COD_SRC,
                         'name of the DALYs-by-wealth plot', 'DALYS by Wealth and Cause, 2015-2019')

DRAW = 0  # Each job has a single draw
TOTAL_LABEL = '__TOTAL__'

agegrps, agegrplookup = make_age_grp_lookup()
calperiods, calperiodlookup = make_calendar_period_lookup()
ADULT_AGE_GROUPS = ['15-19', '20-24', '25-29', '30-34', '35-39', '40-44', '45-49']
CADRES_TO_PLOT = ['DCSA', 'Nursing_and_Midwifery', 'Clinical', 'Pharmacy']  # as in analysis_hsi_descriptions (Fig3)
FIG5_APPTS = ['AccidentsandEmerg', 'AntenatalTotal', 'Csection', 'Delivery', 'EPI', 'EstAdult', 'FamPlan',
              'IPAdmission', 'InpatientDays', 'MaleCirc', 'MentalAll', 'NewAdult', 'OPD', 'Peds', 'TBNew',
              'U5Malnutr', 'VCTTests']  # as in plot_appt_use_by_hsi


# =====================================================================================================================
# Extraction functions: one per logged quantity. Each takes {key: DataFrame} (the logs of one module for one run) and
# returns a pd.Series (or a dict of pd.Series). They follow the functions used in the plotting scripts.
# =====================================================================================================================

def _year(df):
    return pd.to_datetime(df['date']).dt.year


def _drop_outside(df, period):
    return df.drop(index=df.index[~pd.to_datetime(df['date']).between(*period)])


# --- 1_ analysis_demography_calibrations ---

def pop_by_sex_and_year(d):
    df = d['population']
    s = df.assign(year=_year(df)).set_index('year')[['total', 'male', 'female']].stack()
    s.index.names = ['year', 'sex']
    return s.groupby(level=['year', 'sex']).mean()


def pop_by_sex_age_and_year(d):
    out = dict()
    for sex, key in (('F', 'age_range_f'), ('M', 'age_range_m')):
        df = d[key]
        out[sex] = df.assign(year=_year(df)).drop(columns=['date']).groupby('year').mean().stack()
    s = pd.concat(out)
    s.index.names = ['sex', 'year', 'age_grp']
    return s


def births_by_period(d):
    df = d['on_birth']
    by_year = df.groupby(_year(df)).size()
    return by_year.groupby(by_year.index.map(calperiodlookup)).sum()


def asfr_by_year_and_age(d):
    births = d['on_birth']
    births = births.drop(births.index[births.mother == -1])
    births = births.groupby(
        [_year(births).rename('year'), births['mother_age_at_pregnancy'].map(agegrplookup).rename('age_grp')]
    ).size()
    women = d['age_range_f']
    women = women.assign(year=_year(women)).set_index('year')[ADULT_AGE_GROUPS].groupby(level=0).mean().stack()
    women.index.names = ['year', 'age_grp']
    return births.reindex(women.index, fill_value=0) / women


def contraception_annual_mean_usage(d):
    _df = d['contraception_use_summary']
    _x = _df.assign(year=_df['date'].dt.year).set_index('year').drop(columns=['date']) \
        .apply(lambda row: row / row.sum(), axis=1)
    return _x.groupby(_x.index).mean().stack()


def contraception_usage_by_age_and_year(d):
    _df = d['contraception_use_summary_by_age']
    _x = _df.assign(year=_df['date'].dt.year).set_index('year').drop(columns=['date']).sort_index()
    _x = unflatten_flattened_multi_index_in_logging(_x)
    out = list()
    for _age in ADULT_AGE_GROUPS:
        q = _x.loc[:, (slice(None), _age)].copy()
        q.columns = q.columns.droplevel(1)
        q = pd.DataFrame(q.apply(lambda row: row / row.sum(), axis=1).groupby(q.index).mean().stack())
        q['age_range'] = _age
        out.append(q)
    return pd.concat(out).set_index('age_range', append=True)[0]


def deaths_by_period_sex_agegrp(d):
    df = d['death']
    df['year'] = df['date'].dt.year
    df['Age_Grp'] = df['age'].map(agegrplookup).astype(make_age_grp_types())
    df['Period'] = df['year'].map(calperiodlookup).astype(make_calendar_period_type())
    df['Sex'] = df['sex']
    return df.groupby(by=['Period', 'Sex', 'Age_Grp'])['person_id'].count()


# --- 2_ analysis_cause_of_death_and_disability_calibrations ---

def deaths_by_period_sex_agegrp_label(d):
    """Average number of deaths per year within five-year periods (as in the plots: divided by 5)."""
    df = d['death']
    _, agegrplookup_ = make_age_grp_lookup()
    _, calperiodlookup_ = make_calendar_period_lookup()
    df["year"] = df["date"].dt.year
    df["age_grp"] = df["age"].map(agegrplookup_).astype(make_age_grp_types())
    df["period"] = df["year"].map(calperiodlookup_).astype(make_calendar_period_type())
    return df.groupby(by=["period", "sex", "age_grp", "label"])["person_id"].count() / 5.0


def dalys_by_period_sex_agegrp_label(d):
    """Average number of DALYs per year within five-year periods (as in the plots: divided by 5)."""
    df = d['dalys_stacked_by_age_and_time']
    _, calperiodlookup_ = make_calendar_period_lookup()
    df['age_grp'] = df['age_range'].astype(make_age_grp_types())
    df["period"] = df["year"].map(calperiodlookup_).astype(make_calendar_period_type())
    df = df.drop(columns=['date', 'age_range', 'year'])
    df = df.groupby(by=["period", "sex", "age_grp"]).sum().stack()
    df.index = df.index.set_names('label', level=3)
    return df / 5.0


def dalys_by_wealth_and_label(d):
    _df = d['dalys_by_wealth_stacked_by_age_and_time']
    wealth_cats = {5: '0-19%', 4: '20-39%', 3: '40-59%', 2: '60-79%', 1: '80-100%'}
    return _df \
        .loc[_df['year'].between(*[dt.year for dt in COD_TARGET_PERIOD])] \
        .drop(columns=['date', 'year']) \
        .assign(
            li_wealth=lambda x: x['li_wealth'].map(wealth_cats).astype(
                pd.CategoricalDtype(wealth_cats.values(), ordered=True)
            )
        ).melt(id_vars=['li_wealth'], var_name='label') \
        .groupby(by=['li_wealth', 'label'])['value'] \
        .sum()


# --- 3_ analysis_hsi_descriptions ---

def hsi_counts_by_treatment_id(d):
    _df = d['HSI_Event']
    _counts_by_treatment_id = _df \
        .loc[pd.to_datetime(_df['date']).between(*HSI_TARGET_PERIOD), 'TREATMENT_ID'] \
        .apply(pd.Series) \
        .sum() \
        .astype(int)
    return _counts_by_treatment_id.groupby(level=0).sum()


def capacity_by_facility_by_month(d):
    _df = _drop_outside(d['Capacity'], HSI_TARGET_PERIOD)
    _df = _df.set_index('date')
    _all = _df['Frac_Time_Used_Overall']
    _df = _df['Frac_Time_Used_By_Facility_ID'].apply(pd.Series)
    _df.columns = _df.columns.astype(int)
    _df = _df.reindex(columns=sorted(_df.columns))
    _df['All'] = _all
    try:
        grouper = pd.Grouper(freq="ME")  # month-end (pandas >= 2.2)
        return _df.groupby(grouper).mean().stack()
    except ValueError:
        return _df.groupby(pd.Grouper(freq="M")).mean().stack()  # older pandas


def capacity_by_officer_and_level(d):
    _df = _drop_outside(d['Capacity'], HSI_TARGET_PERIOD)
    _df = _df.set_index('date')
    _df = _df['Frac_Time_Used_By_OfficerType'].apply(pd.Series).mean()
    _df.index = unflatten_flattened_multi_index_in_logging(_df.index)
    return _df


def frac_of_beddays_used(d):
    _df = _drop_outside(d['FractionOfBedDaysUsed'], HSI_TARGET_PERIOD)
    return _df.set_index('date').mean()


def consumables_summary(d):
    """One pass through the Consumables log (it is slow), giving what Fig6 and Table 2 need."""
    _df = _drop_outside(d['Consumables'], HSI_TARGET_PERIOD)
    quantity = defaultdict(float)
    calls = defaultdict(int)
    affected = Counter()
    for tid, available, not_available in zip(_df['TREATMENT_ID'], _df['Item_Available'], _df['Item_NotAvailable']):
        available = eval(available)
        not_available = eval(not_available)
        for item, num in available.items():
            quantity[('Available', item)] += num
            calls[item] += 1
        for item, num in not_available.items():
            quantity[('Not_Available', item)] += num
            calls[item] += 1
        if not_available:
            affected[tid.split('_')[0]] += 1
    return {
        'quantity': pd.Series(quantity, dtype=float),
        'calls': pd.Series(calls, dtype=float),
        'affected': pd.Series(affected, dtype=float),
    }


def capacity_by_clinic_and_officer(d):
    _df = d['Capacity_By_FacID_and_Officer']
    s = _df.loc[pd.to_datetime(_df['date']).between(*HSI_TARGET_PERIOD)].drop(columns=['date']).mean()
    s.index = unflatten_flattened_multi_index_in_logging(s.index)
    clinics = s.index.get_level_values('clinic')
    officers = s.index.get_level_values('facID_and_officer').map(lambda x: x.split('_')[3])
    s = s.groupby(by=[clinics, officers]).mean()
    s.index.names = ['clinic', 'officer']
    return s


# --- 4_ analysis_compare_appt_usage_real_and_simulation ---

def appts_by_level(d):
    """Mean number of appointments per year in the target period, by facility level and appointment type."""
    _df = d['HSI_Event']
    raw = _df.loc[pd.to_datetime(_df['date']).between(*APPT_TARGET_PERIOD), 'Number_By_Appt_Type_Code_And_Level']
    wide = pd.concat({idx: pd.DataFrame.from_dict(mydict) for idx, mydict in raw.items()}).unstack().fillna(0.0)
    wide = wide.rename(columns=appt_dict, level=1).rename(columns={'1b': '2'}, level=0)
    wide = wide.T.groupby(level=[0, 1]).sum().T
    return wide.mean(axis=0)


@dataclass
class LogBase:
    """A quantity extracted from one module's log, for each run."""
    name: str
    section: str
    module: str
    keys: tuple
    fn: Callable
    scale: bool


def simulated_years(d):
    """Years simulated: the population is logged on 1 January of each simulated year."""
    years = sorted(set(_year(d['population'])))
    return pd.Series(1.0, index=pd.Index(years, name='year'))


YEARS_BASE = LogBase('sim_years', 'all', 'tlo.methods.demography', ('population',), simulated_years, False)

# Where the time is in each quantity, so that only the years simulated by BOTH jobs are compared:
# (kind, level) with kind 'year' (a calendar year), 'period' (a five-year period, kept only if fully covered) or
# 'month' (a date).
TIME_LEVEL_OF_BASE = {
    'pop_sex_year': ('year', 'year'),
    'pop_sex_age_year': ('year', 'year'),
    'asfr': ('year', 'year'),
    'contraception': ('year', 0),
    'contraception_by_age': ('year', 0),
    'births_period': ('period', 0),
    'deaths_period': ('period', 'Period'),
    'deaths_cause': ('period', 'period'),
    'dalys_cause': ('period', 'period'),
    'capacity_facility': ('month', 0),
}


def period_years(period: str) -> set:
    start, end = map(int, period.split('-'))
    return set(range(start, end + 1))


def restrict_to_years(s: pd.Series, base: str, years: set) -> pd.Series:
    """Keep only the entries of `s` that fall within `years` (for a five-year period: entirely within)."""
    if base not in TIME_LEVEL_OF_BASE or s.empty:
        return s
    kind, level = TIME_LEVEL_OF_BASE[base]
    values = s.index.get_level_values(level)
    if kind == 'year':
        keep = values.isin(list(years))
    elif kind == 'month':
        keep = pd.Index(pd.to_datetime(values).year).isin(list(years))
    else:
        keep = [str(v) != '2100+' and period_years(str(v)) <= years for v in values]
    return s[np.asarray(keep)]


LOG_BASES = [
    LogBase('pop_sex_year', '1', 'tlo.methods.demography', ('population',), pop_by_sex_and_year, True),
    LogBase('pop_sex_age_year', '1', 'tlo.methods.demography', ('age_range_f', 'age_range_m'),
            pop_by_sex_age_and_year, True),
    LogBase('births_period', '1', 'tlo.methods.demography', ('on_birth',), births_by_period, True),
    LogBase('asfr', '1', 'tlo.methods.demography', ('on_birth', 'age_range_f'), asfr_by_year_and_age, False),
    LogBase('deaths_period', '1', 'tlo.methods.demography', ('death',), deaths_by_period_sex_agegrp, True),
    LogBase('contraception', '1', 'tlo.methods.contraception', ('contraception_use_summary',),
            contraception_annual_mean_usage, False),
    LogBase('contraception_by_age', '1', 'tlo.methods.contraception', ('contraception_use_summary_by_age',),
            contraception_usage_by_age_and_year, False),
    LogBase('deaths_cause', '2', 'tlo.methods.demography', ('death',), deaths_by_period_sex_agegrp_label, True),
    LogBase('dalys_cause', '2', 'tlo.methods.healthburden', ('dalys_stacked_by_age_and_time',),
            dalys_by_period_sex_agegrp_label, True),
    LogBase('dalys_wealth', '2', 'tlo.methods.healthburden', ('dalys_by_wealth_stacked_by_age_and_time',),
            dalys_by_wealth_and_label, True),
    LogBase('hsi_by_tid', '3', 'tlo.methods.healthsystem.summary', ('HSI_Event',), hsi_counts_by_treatment_id, True),
    LogBase('capacity_facility', '3', 'tlo.methods.healthsystem', ('Capacity',), capacity_by_facility_by_month, False),
    LogBase('capacity_officer', '3', 'tlo.methods.healthsystem', ('Capacity',), capacity_by_officer_and_level, False),
    LogBase('beddays', '3', 'tlo.methods.healthsystem.summary', ('FractionOfBedDaysUsed',), frac_of_beddays_used,
            False),
    LogBase('consumables', '3', 'tlo.methods.healthsystem', ('Consumables',), consumables_summary, True),
    LogBase('capacity_clinic', '3', 'tlo.methods.healthsystem.summary', ('Capacity_By_FacID_and_Officer',),
            capacity_by_clinic_and_officer, False),
    LogBase('appts_level', '4', 'tlo.methods.healthsystem.summary', ('HSI_Event',), appts_by_level, True),
]


# =====================================================================================================================
# Extraction of all runs of one job
# =====================================================================================================================

def get_runs(results_folder: Path) -> List[int]:
    info = get_scenario_info(results_folder)
    if info['number_of_draws'] != 1:
        print(f"WARNING: {results_folder} has {info['number_of_draws']} draws; only draw {DRAW} is compared.")
    return list(range(info['runs_per_draw']))


def get_scaling_factor(results_folder: Path, run: int) -> float:
    return load_pickled_dataframes(results_folder, DRAW, run, 'tlo.methods.population')[
        'tlo.methods.population']['scaling_factor']['scaling_factor'].values[0]


def make_hsi_counter(appt_time: Optional[dict], officer_categories: list, tags: set):
    """Build the function given to `bin_hsi_event_details`, computing what Fig2, Fig3 (3_) and 5_ need in one pass."""
    def construct_counts(event_details, count):
        counts = Counter()
        tid = event_details["treatment_id"]
        short_tid = tid.split("_")[0]
        for appt_type, appt_number in event_details["appt_footprint"]:
            n = count * appt_number
            if 'fig2' in tags:
                counts[('fig2', short_tid, get_coarse_appt_type(appt_type))] += n
            if 'fig5' in tags:
                counts[('fig5', tid, appt_type)] += n
            if 'fig3' in tags:
                for officer_category in officer_categories:
                    t = appt_time.get((appt_type, event_details["facility_level"], officer_category), 0)
                    if t:
                        counts[('fig3', officer_category, short_tid)] += n * t
        return counts
    return construct_counts


def _run_of(key):
    """Run number from a key of the dict returned by `bin_hsi_event_details` (a (draw, run) tuple)."""
    return key[-1] if isinstance(key, tuple) else key


def extract_job(results_folder: Path, runs: List[int], bases: List[LogBase], hsi_tags: set,
                resourcefilepath: Path):
    """Return ({base_name: {run: pd.Series}}, {base_name: [error messages]})."""
    results: Dict[str, Dict[int, pd.Series]] = defaultdict(dict)
    errors: Dict[str, List[str]] = defaultdict(list)

    modules = sorted({b.module for b in bases})
    for run in runs:
        print(f"  {results_folder.name}: run {run}", flush=True)
        multiplier = None
        if any(b.scale for b in bases):
            try:
                multiplier = get_scaling_factor(results_folder, run)
            except KeyError:
                msg = (f"run {run}: no scaling factor (tlo.methods.population.pickle missing?) - "
                       "run rebuild_pickles.py on this job")
                for b in bases:
                    if b.scale:
                        errors[b.name].append(msg)

        for module in modules:
            try:
                log = load_pickled_dataframes(results_folder, DRAW, run, module)[module]
            except KeyError:
                for b in bases:
                    if b.module == module:
                        errors[b.name].append(f"run {run}: {module}.pickle not found")
                continue
            for b in (b for b in bases if b.module == module):
                if b.scale and multiplier is None:
                    continue
                try:
                    out = b.fn({k: log[k].copy() for k in b.keys})
                except Exception as e:  # noqa: BLE001 - report and carry on with the other quantities
                    errors[b.name].append(f"run {run}: {type(e).__name__}: {e}")
                    continue
                outs = out if isinstance(out, dict) else {'': out}
                for suffix, s in outs.items():
                    name = f"{b.name}:{suffix}" if suffix else b.name
                    results[name][run] = s * multiplier if b.scale else s
            del log
            gc.collect()

    # Quantities derived from the HSI event details (one pass per distinct target period)
    if hsi_tags:
        appt_time, officer_categories = None, []
        if 'fig3' in hsi_tags:
            appointment_time_table = pd.read_csv(
                resourcefilepath / 'healthsystem' / 'human_resources' / 'definitions' / 'ResourceFile_Appt_Time_Table.csv',
                index_col=["Appt_Type_Code", "Facility_Level", "Officer_Category"]
            )
            appt_time = appointment_time_table.Time_Taken_Mins.to_dict()
            officer_categories = appointment_time_table.index.levels[
                appointment_time_table.index.names.index("Officer_Category")].to_list()

        tags_by_period = defaultdict(set)
        for tag in hsi_tags:
            tags_by_period[tuple(HSI_APPT_TARGET_PERIOD if tag == 'fig5' else HSI_TARGET_PERIOD)].add(tag)

        for period, tags in tags_by_period.items():
            print(f"  {results_folder.name}: HSI event details {sorted(tags)}", flush=True)
            try:
                binned = bin_hsi_event_details(
                    results_folder, make_hsi_counter(appt_time, officer_categories, tags), *period, True)
            except Exception as e:  # noqa: BLE001
                for tag in tags:
                    errors[f"hsi_bins:{tag}"].append(f"{type(e).__name__}: {e}")
                continue
            for key, counter in binned.items():
                run = _run_of(key)
                if run not in runs:
                    continue
                for tag in tags:
                    results[f"hsi_bins:{tag}"][run] = pd.Series(
                        {k[1:]: v for k, v in counter.items() if k[0] == tag}, dtype=float)

    return results, errors


# =====================================================================================================================
# Figure families: which quantity (and which transformation of it) each figure shows
# =====================================================================================================================

@dataclass
class Family:
    section: str
    figures: List[str]
    description: str
    base: str
    transform: Callable[[pd.Series], pd.Series] = lambda s: s
    add_total: bool = False  # add a test of the sum of all elements (for counts)
    fill_value: Optional[float] = 0.0  # value for elements missing in a run (None for rates: leave missing)
    required_years: Optional[set] = None  # years the figure needs (both jobs must have simulated them all)


def unit_of(fam: 'Family'):
    """Return (unit, scale) for the values of a figure, on the scale used by the plot's axis: values are multiplied
    by `scale` (e.g. 1e-3 when the plot shows thousands, 100 when it shows percent) and `unit` says what they are."""
    name = fam.figures[0]
    hsi_period = f"{HSI_TARGET_PERIOD[0].year}-{HSI_TARGET_PERIOD[1].year}"
    appt_period = f"{APPT_TARGET_PERIOD[0].year}-{APPT_TARGET_PERIOD[1].year}"
    m = re.match(r'^2_(?:A_|B_)?(Deaths|DALYs)_', name)
    what = m.group(1) if m else ''
    mp = re.search(r'(\d{4}-\d{4})', name)
    period = mp.group(1) if mp else ''
    per_year = f'{what} per year, average over {period}'
    rules = [
        # (pattern on the PNG name, unit, scale)                                    # axis of the plot
        (r'^1_Pop_Over_Time', 'persons (millions)', 1e-6),                         # Population Size (millions)
        (r'^1_Pop_Males_Females', 'persons (millions)', 1e-6),                     # Population Size (millions)
        (r'^1_Pop_Size_', 'persons (thousands)', 1e-3),                            # Population (1000s)
        (r'^1_Births_Over_Time', 'births per five-year period (millions)', 1e-6),  # Births per period (millions)
        (r'^1_Contraception', 'proportion of women (0-1)', 1.0),                   # Proportion
        (r'^1_asfr_model_vs_data_average', 'live births per woman-year', 1.0),    # Live births per woman-year
        (r'^1_asfr', 'live births per woman per year', 1.0),                      # Live births per woman
        (r'^1_Deaths_OverTime', 'deaths per five-year period (millions)', 1e-6),   # Number per period (millions)
        (r'^1_Deaths_By_Age', 'deaths per five-year period (thousands)', 1e-3),   # Deaths per period (thousands)
        (r'^2_.*_scaled\.png$', f'share of {what} within the age-group (0-1)', 1.0),  # scaled bars (0-1)
        (r'^2_.*_PieChart_', f'% of all {what}', 100.0),                           # pie chart labels in %
        (r'^2_DALYS_by_Wealth', f'DALYs, total over {period} (millions)', 1e-6),  # Number of DALYs (/1e6)
        (r'^2_Deaths_.*_StackedBars', f'{per_year}', 1.0),                         # Deaths per year
        (r'^2_DALYs_.*_StackedBars', f'{per_year} (thousands)', 1e-3),             # DALYs per year (/1000)
        (r'^2_', f'{per_year} (thousands)', 1e-3),                                 # line graphs & scatter (thousands)
        (r'^3_Fig1_', f'HSI events, total over {hsi_period}', 1.0),                # treemap of counts
        (r'^3_Fig2_', f'appointments, total over {hsi_period} (millions)', 1e-6),  # Number of appointments (millions)
        (r'^3_Fig3_', "share of the cadre's time (0-1)", 1.0),                     # treemap of shares
        (r'^3_Fig4_.*By_Month', 'fraction of available healthcare-worker time used (0-1)', 1.0),  # Fraction
        (r'^3_Fig4_', '% of available healthcare-worker time used', 100.0),        # Percent of time ... used
        (r'^3_Fig5_', '% of bed-days used', 100.0),                                # Percent of time that is used
        (r'^3_Fig6_HSI_Affected', f'consumables requests with an item not available, total over {hsi_period}', 1.0),
        (r'^3_Fig6_', f'number of items requested, total over {hsi_period} (millions)', 1e-6),  # (Millions)
        (r'^3_Table_Of_Frequency', 'share of all calls for consumables (0-1)', 1.0),
        (r'^3_Fig7_', 'capacity (dimensionless, as logged)', 1.0),
        (r'^4_.*fraction_per_level', 'share of the appointment type delivered at each level (0-1)', 1.0),
        (r'^4_.*all_facility_levels', f'appointments per year, average over {appt_period} (millions)', 1e-6),
        (r'^4_', f'appointments per year, average over {appt_period}', 1.0),
        (r'^5_', 'share of the appointment type (0-1)', 1.0),
    ]
    for pattern, unit, scale in rules:
        if re.search(pattern, name):
            return unit, scale
    return '', 1.0


def _png(prefix, stub):
    return f"{prefix}_{stub}.png"


def _png4(name_of_plot):
    return f"4_{name_of_plot.replace(',', '').replace(chr(10), '_').replace(' ', '_')}.png"


def _share_within(s, level):
    return s / s.groupby(level=level).transform('sum')


def _labels_in(results_a, results_b, base, level):
    labels = set()
    for res in (results_a, results_b):
        for s in res.get(base, {}).values():
            if level in s.index.names:
                labels |= set(s.index.get_level_values(level))
    return sorted(labels, key=str)


def _years_of_period(period) -> set:
    return set(range(period[0].year, period[1].year + 1))


def build_families(sections: set, skip_consumables: bool, results_a, results_b, common_years: set) -> List[Family]:
    """The figures to compare. Figures for years not simulated by both jobs are skipped (as the plots skip years that
    were not simulated); figures for a fixed period are marked as not compared if that period is not covered."""
    fams: List[Family] = []
    sim_years = common_years

    if '1' in sections:
        fams += [
            Family('1', [_png(1, 'Pop_Over_Time')], 'Total population size by year (scaled)', 'pop_sex_year',
                   lambda s: s.xs('total', level='sex')),
        ]
        if 2018 in sim_years:
            fams.append(Family('1', [_png(1, 'Pop_Males_Females_2018')], 'Population size in 2018, by sex (scaled)',
                               'pop_sex_year', lambda s: s.xs(2018, level='year').drop('total')))
        for year in PYRAMID_YEARS:
            if year in sim_years:  # as in the plotting script: `if year in pop_model.index`
                fams.append(Family('1', [_png(1, f'Pop_Size_{year}')],
                                   f'Population pyramid in {year}: number by sex and age-group (scaled)',
                                   'pop_sex_age_year', lambda s, y=year: s.xs(y, level='year'), add_total=True))
        fams += [
            Family('1', [_png(1, f'Births_Over_Time_{tp}') for tp in BIRTHS_PLOT_PERIODS],
                   'Number of births per five-year period (scaled)', 'births_period', add_total=True),
            Family('1', [_png(1, 'Contraception_1549')],
                   'Proportion of women 15-49 using each contraceptive method, by year', 'contraception'),
        ]
        for age in ADULT_AGE_GROUPS:
            fams.append(Family('1', [_png(1, f'Contraception_use_over_time_{age}')],
                               f'Proportion of women {age}y using each contraceptive method, by year',
                               'contraception_by_age', lambda s, a=age: s.xs(a, level='age_range')))
        if CONTRACEPTION_YEAR in sim_years:
            fams.append(Family('1', [_png(1, f'Contraception_use_by_age_in_year_{CONTRACEPTION_YEAR}')],
                               f'Proportion using each contraceptive method in {CONTRACEPTION_YEAR}, by age-group',
                               'contraception_by_age', lambda s: s.xs(CONTRACEPTION_YEAR, level=0)))
        if period_years(ASFR_AVERAGE_PERIOD) <= sim_years:
            fams.append(Family('1', [_png(1, f'asfr_model_vs_data_average_by_age_{ASFR_AVERAGE_PERIOD}')],
                               f'Age-specific fertility rate averaged over {ASFR_AVERAGE_PERIOD}, by age-group',
                               'asfr',
                               lambda s: s.groupby([s.index.get_level_values('year').map(calperiodlookup),
                                                    s.index.get_level_values('age_grp')]).mean().xs(
                                   ASFR_AVERAGE_PERIOD, level=0),
                               fill_value=None))
        fams += [
            Family('1', [_png(1, 'asfr_model_vs_data')], 'Age-specific fertility rate, by year and age-group',
                   'asfr', lambda s: s[s.index.get_level_values('year') >= ASFR_FIRST_YEAR], fill_value=None),
            Family('1', [_png(1, 'Deaths_OverTime')], 'Number of deaths per five-year period (scaled)',
                   'deaths_period', lambda s: s.groupby(level='Period').sum(), add_total=True),
        ]
        first, end_excl = DEATHS_BY_AGE_YEARS
        for period in calperiods:
            if period == '2100+':
                continue
            start_y, end_y = map(int, period.split('-'))
            plotted = (first <= start_y) and (end_y < end_excl)  # the rule in the plotting script
            simulated = period_years(period) <= sim_years  # whole period simulated by both jobs
            if plotted and simulated:
                for sex in ['F', 'M']:
                    fams.append(Family('1', [_png(1, f'Deaths_By_Age_{sex}_{period}')],
                                       f'Number of deaths in {period}, {sex}, by age-group (scaled)', 'deaths_period',
                                       lambda s, p=period, x=sex: s.xs(p, level='Period').xs(x, level='Sex'),
                                       add_total=True))

    if '2' in sections:
        base_of = {'Deaths': 'deaths_cause', 'DALYs': 'dalys_cause'}
        for what, p in COD_GRAPHS:  # the calls to make_std_graphs(what=..., period=...) in the plotting script
            base = base_of[what]
            n_before = len(fams)

            def sel(s, _p=p):
                return s.xs(_p, level='period')
            for sex in ['F', 'M']:
                fams.append(Family(
                    '2', [_png(2, f"{what}_{p}_{sex}_StackedBars_ModelvsGBD_")],
                    f'{what} per year in {p}, {sex}: number by age-group and cause (scaled)', base,
                    lambda s, x=sex, f=sel: f(s).xs(x, level='sex'), add_total=True))
                fams.append(Family(
                    '2', [_png(2, f"{what}_{p}_{sex}_StackedBars_ModelvsGBD_scaled")],
                    f'{what} in {p}, {sex}: share of each cause within each age-group', base,
                    lambda s, x=sex, f=sel: _share_within(f(s).xs(x, level='sex'), 'age_grp')))
            fams.append(Family('2', [_png(2, f"{what}_{p}_PieChart_Model")],
                               f'{what} in {p}: share of each cause', base,
                               lambda s, f=sel: (lambda t: t / t.sum())(f(s).groupby(level='label').sum())))
            exclude_other = what == 'DALYs'  # as in the scatter plot
            fams.append(Family(
                '2', [_png(2, f"A_{what}_{p}_Scatter_Plot")], f'{what} per year in {p}: total by cause (scaled)', base,
                lambda s, f=sel, ex=exclude_other: (lambda t: t.drop('Other', errors='ignore') if ex else t)(
                    f(s).groupby(level='label').sum()), add_total=True))
            for cause in _labels_in(results_a, results_b, base, 'label'):
                fams.append(Family(
                    '2', [_png(2, f"B_{what}_{p}_AgeAndSexSpecificLineGraph_{cause.replace(' / ', '_')}")],
                    f'{what} per year in {p} due to {cause}: by sex and age-group (scaled)', base,
                    lambda s, c=cause, f=sel: f(s).xs(c, level='label'), add_total=True))
            for fam in fams[n_before:]:
                fam.required_years = period_years(p)
        wealth_period = f"{COD_TARGET_PERIOD[0].year}-{COD_TARGET_PERIOD[1].year}"
        fams.append(Family('2', [_png(2, WEALTH_PLOT_NAME.replace(' ', '_'))],
                           f'Total DALYs in {wealth_period}, by wealth quintile and cause (scaled)', 'dalys_wealth',
                           add_total=True, required_years=_years_of_period(COD_TARGET_PERIOD)))

    if '3' in sections:
        fams += [
            Family('3', [_png(3, 'Fig1_Proportion_of_HSI_Events_by_TREATMENT_ID')],
                   'Number of HSI events by TREATMENT_ID (scaled)', 'hsi_by_tid', add_total=True),
            Family('3', [_png(3, 'Fig1_HSI_Events_by_TREATMENT_ID_(Short)')],
                   'Number of HSI events by short TREATMENT_ID (scaled)', 'hsi_by_tid',
                   lambda s: s.groupby(s.index.map(lambda x: x.split('_')[0] + '*')).sum(), add_total=True),
            Family('3', [_png(3, 'Fig2_Appointment_Used_by_Each_TREATMENT_ID'), _png(3, 'Fig2_Appointment_Types_Used')],
                   'Number of appointments by short TREATMENT_ID and coarse appointment type (scaled)',
                   'hsi_bins:fig2', add_total=True),
            Family('3', [_png(3, 'Fig3_Proportion_of_Time_Used_For_Selected_Cadre_by_TREATMENT_ID_(Short)')],
                   'Share of each cadre\'s time used by each short TREATMENT_ID', 'hsi_bins:fig3',
                   lambda s: _share_within(s[s.index.get_level_values(0).isin(CADRES_TO_PLOT)], 0)),
            Family('3', [_png(3, 'Fig4_Usage_of_Healthcare_Worker_Time_By_Month')],
                   'Fraction of healthcare-worker time used, all facilities, by month', 'capacity_facility',
                   lambda s: s.xs('All', level=1), fill_value=None),
            Family('3', [_png(3, 'Fig4_Usage_of_Healthcare_Worker_Time_(Average)')],
                   'Fraction of healthcare-worker time used, average over the period, by facility', 'capacity_facility',
                   lambda s: s.groupby(level=1).mean(), fill_value=None),
            Family('3', [_png(3, 'Fig4_Usage_of_Healthcare_Worker_Time_by_Cadre_and_Facility_Level')],
                   'Fraction of time used, by cadre and facility level', 'capacity_officer', fill_value=None),
            Family('3', [_png(3, 'Fig5_Usage_of_Bed-Days_Used')], 'Fraction of bed-days used, by bed type', 'beddays',
                   fill_value=None),
        ]
        if not skip_consumables:
            fams += [
                Family('3', [_png(3, 'Fig6_Demand_For_Consumables')],
                       'Quantity of consumables requested, by availability and item code (scaled)',
                       'consumables:quantity', add_total=True),
                Family('3', [_png(3, 'Fig6_Consumables_Not_Available')],
                       'Quantity of consumables requested but not available, by item code (scaled)',
                       'consumables:quantity', lambda s: s.xs('Not_Available', level=0), add_total=True),
                Family('3', [_png(3, 'Fig6_HSI_Affected_by_Unavailable_Consumables_(by_Short_TREATMENT_ID)')],
                       'Number of HSI affected by unavailable consumables, by short TREATMENT_ID (scaled)',
                       'consumables:affected', add_total=True),
                Family('3', ['3_Table_Of_Frequency_Consumables_Requested.csv'],
                       'Relative frequency of calls to each item code', 'consumables:calls', lambda s: s / s.sum()),
            ]
        for clinic in _labels_in(results_a, results_b, 'capacity_clinic', 'clinic'):
            fams.append(Family('3', [_png(3, f'Fig7_Capacity_of_{clinic}_(Average_Across_Facilities)'.replace(' ', '_'))],
                               f'Capacity of {clinic}, average across facilities, by officer', 'capacity_clinic',
                               lambda s, c=clinic: s.xs(c, level='clinic'), fill_value=None))

    if '4' in sections:
        fams += [
            Family('4', [_png4('Model vs Data usage per appt type at all facility levels'
                               '\n[Model average annual, Adjusted Data average annual]'),
                         _png4('Model vs Data on average annual health service volume'),
                         _png4('Model vs Data usage per appointment type at all facility levels'
                               '\n[Model average annual 95% CI, Adjusted Data average annual]'),
                         _png4('Model vs Data usage per appointment type at all facility levels'
                               '\n[Model average annual 95% CI, Adjusted & Unadjusted Data average annual]')],
                   'Number of appointments per year, all facility levels, by appointment type (scaled)',
                   'appts_level', lambda s: s.groupby(level=1).sum(), add_total=True),
            Family('4', [_png4('Model vs Data usage per appt type per facility level'
                               '\n[Model average annual, Adjusted Data average annual]')],
                   'Number of appointments per year, by facility level and appointment type (scaled)',
                   'appts_level', add_total=True),
            Family('4', [_png4('Model vs Data usage per appointment type on fraction per level'
                               '\n[Model average annual, Adjusted & Unadjusted Data average annual]')],
                   'Share of each appointment type delivered at each facility level', 'appts_level',
                   lambda s: _share_within(s, 1)),
        ]

    if '5' in sections:
        def fig5(s, short):
            df = s.rename_axis(['tid', 'appt']).reset_index(name='n')
            df['appt'] = df['appt'].replace(appt_dict)
            if short:
                df['tid'] = df['tid'].str.split('_').str[0]
            t = df.groupby(['appt', 'tid'])['n'].sum()
            t = t[t.index.get_level_values('appt').isin(FIG5_APPTS)]
            return _share_within(t, 'appt')
        fams += [
            Family('5', [_png(5, 'Proportion_of_Appointment_Use_by_TREATMENT_ID_per_Appointment_Type')],
                   'Share of each appointment type used by each TREATMENT_ID', 'hsi_bins:fig5',
                   lambda s: fig5(s, short=False)),
            Family('5', [_png(5, 'Proportion_of_Appointment_Use_by_SHORT_TREATMENT_ID_per_Appointment_Type')],
                   'Share of each appointment type used by each short TREATMENT_ID', 'hsi_bins:fig5',
                   lambda s: fig5(s, short=True)),
        ]

    # Figures of the health-system scripts use a fixed period: it must be covered by both jobs
    period_of_section = {'3': HSI_TARGET_PERIOD, '4': APPT_TARGET_PERIOD, '5': HSI_APPT_TARGET_PERIOD}
    for fam in fams:
        if fam.section in period_of_section and fam.required_years is None:
            fam.required_years = _years_of_period(period_of_section[fam.section])

    return fams


# =====================================================================================================================
# Statistics
# =====================================================================================================================

def _element_labels(index) -> List[str]:
    if isinstance(index, pd.MultiIndex):
        return [' | '.join(map(str, t)) for t in index]
    return [str(i) for i in index]


def family_matrix(fam: Family, per_run: Dict[int, pd.Series], runs: List[int], years: set) -> pd.DataFrame:
    """Rows: elements of the figure; columns: runs. Only the years in `years` are used."""
    cols = dict()
    for run in runs:
        try:
            s = fam.transform(restrict_to_years(per_run[run], fam.base, years))
        except KeyError:
            s = pd.Series(dtype=float)  # e.g. a cause that never occurred in this run
        s = pd.to_numeric(s, errors='coerce').astype(float)
        if fam.add_total:
            s = pd.concat([s.set_axis(_element_labels(s.index)), pd.Series({TOTAL_LABEL: np.nansum(s.values)})])
        else:
            s = s.set_axis(_element_labels(s.index))
        cols[run] = s[~s.index.duplicated()]
    return pd.DataFrame(cols)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = ok.sum()
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def paired_comparison(a: pd.DataFrame, b: pd.DataFrame, test: str) -> pd.DataFrame:
    """Compare matrices a and b (rows: elements, columns: paired runs), element by element."""
    d = b - a
    # Treat floating-point noise as no difference
    scale = np.maximum(np.maximum(a.abs(), b.abs()), 1.0)
    d = d.mask(d.abs() <= 1e-9 * scale, 0.0)
    paired = d.notna()
    a_p, b_p = a.where(paired), b.where(paired)

    n = paired.sum(axis=1)
    mean_a, mean_b = a_p.mean(axis=1), b_p.mean(axis=1)
    mean_d = d.mean(axis=1)
    sd_d = d.std(axis=1, ddof=1)
    se = sd_d / np.sqrt(n)
    dof = (n - 1).where(n > 1)
    tcrit = pd.Series(stats.t.ppf(0.975, dof), index=d.index)

    if test == 'ttest':
        with np.errstate(divide='ignore', invalid='ignore'):
            tstat = mean_d / se
        p = pd.Series(2 * stats.t.sf(np.abs(tstat), dof), index=d.index)
        no_spread = (sd_d == 0)
        p[no_spread] = np.where(mean_d[no_spread] == 0, 1.0, 0.0)  # identical differences in every run
    else:
        p = pd.Series(np.nan, index=d.index)
        for el in d.index:
            x = d.loc[el].dropna().values
            if len(x) < 2:
                continue
            p[el] = 1.0 if np.all(x == 0) else stats.wilcoxon(x).pvalue
    p[n < 2] = np.nan

    with np.errstate(divide='ignore', invalid='ignore'):
        rel = mean_d / mean_a.abs()
    rel[(mean_a == 0) & (mean_d == 0)] = 0.0

    same_sign = pd.concat([(d > 0).sum(axis=1), (d < 0).sum(axis=1)], axis=1).max(axis=1)

    return pd.DataFrame({
        'n_pairs': n,
        'mean_A': mean_a,
        'mean_B': mean_b,
        'mean_diff_B_minus_A': mean_d,
        'ci95_low': mean_d - tcrit * se,
        'ci95_high': mean_d + tcrit * se,
        'rel_diff': rel,
        'runs_with_same_sign': same_sign,
        'p': p,
    })


# =====================================================================================================================
# Reporting
# =====================================================================================================================

def _fmt(x):
    if isinstance(x, (float, np.floating)):
        if np.isnan(x):
            return ''
        if np.isinf(x):
            return 'inf' if x > 0 else '-inf'
        return f"{x:.4g}"
    return html.escape(str(x))


def _pct(x):
    return '' if pd.isna(x) else ('inf' if np.isinf(x) else f"{100 * x:+.2f}%")


def write_report(summary: pd.DataFrame, details: pd.DataFrame, output_folder: Path, header: dict, alpha: float):
    rows = []
    for _, r in summary.iterrows():
        style = " style='background:#fbd5d5'" if r['flagged'] else (
            " style='background:#eeeeee'" if r['status'] != 'compared' else '')
        rows.append(
            f"<tr{style}><td>{r['severity_rank']}</td>"
            f"<td>{'<br>'.join(html.escape(f) for f in r['figures'].split('; '))}</td>"
            f"<td>{html.escape(r['description'])}</td><td>{html.escape(r['status'])}</td>"
            f"<td>{_fmt(r['n_elements'])}</td><td>{_fmt(r['n_significant'])}</td>"
            f"<td>{'YES' if r['flagged'] else ''}</td><td>{_pct(r['max_abs_rel_diff_significant'])}</td>"
            f"<td>{_fmt(r['min_q'])}</td>"
            f"<td>{html.escape(r['largest_significant_changes'])}</td><td>{html.escape(r['unit'])}</td></tr>")

    sections = []
    for _, r in summary[summary['flagged']].iterrows():
        sig = details[(details['figures'] == r['figures']) & details['significant']].copy()
        sig = sig.assign(abs_rel=sig['rel_diff'].abs()).sort_values(['abs_rel', 'q'], ascending=[False, True])
        body = ''.join(
            f"<tr><td>{html.escape(e['element'])}</td><td>{_fmt(e['mean_A'])}</td><td>{_fmt(e['mean_B'])}</td>"
            f"<td>{_fmt(e['mean_diff_B_minus_A'])}</td><td>[{_fmt(e['ci95_low'])}, {_fmt(e['ci95_high'])}]</td>"
            f"<td>{_pct(e['rel_diff'])}</td><td>{int(e['runs_with_same_sign'])}/{int(e['n_pairs'])}</td>"
            f"<td>{_fmt(e['p'])}</td><td>{_fmt(e['q'])}</td></tr>"
            for _, e in sig.head(25).iterrows())
        more = f"<p>... and {len(sig) - 25} more (see comparison_details.csv)</p>" if len(sig) > 25 else ''
        sections.append(
            f"<h3>{r['severity_rank']}. {html.escape(r['figures'])}</h3><p>{html.escape(r['description'])}. "
            f"Unit: {html.escape(r['unit'])}</p>"
            "<table><tr><th>Element</th><th>Mean A</th><th>Mean B</th><th>Mean diff (B-A)</th><th>95% CI</th>"
            f"<th>Rel. diff</th><th>Runs same sign</th><th>p</th><th>q</th></tr>{body}</table>{more}")

    head = ''.join(f"<li><b>{html.escape(k)}</b>: {html.escape(str(v))}</li>" for k, v in header.items())
    page = f"""<html><head><meta charset='utf-8'><title>Comparison of two jobs</title>
<style>body{{font-family:sans-serif;margin:2em}} table{{border-collapse:collapse;margin-bottom:1.5em}}
td,th{{border:1px solid #ccc;padding:4px 8px;font-size:90%;vertical-align:top}} th{{background:#f3f3f3}}</style>
</head><body><h1>Comparison of two jobs (paired by run)</h1><ul>{head}</ul>
<p>Each figure's elements are tested for a non-zero mean paired difference (B - A) across runs; p-values are corrected
within each figure (Benjamini-Hochberg). A figure is <b>flagged</b> if any element has q &lt; {alpha}.
{TOTAL_LABEL} is the sum over all the elements of a figure.</p>
<h2>Summary ({int(summary['flagged'].sum())} of {int((summary['status'] == 'compared').sum())} compared figures
flagged)</h2>
<p>Figures are ranked by severity: flagged figures first, ordered by their largest significant relative difference
(then by the fraction of elements that differ); then the other figures, closest to being flagged first.</p>
<table><tr><th>Rank</th><th>Figure(s)</th><th>What is compared</th><th>Status</th><th>Elements tested</th>
<th>Significant</th><th>Flagged</th><th>Largest significant |rel. diff|</th><th>Min q</th>
<th>Largest significant changes (B vs A, with mean of each job across runs)</th><th>Unit</th></tr>{''.join(rows)}</table>
<h2>Significant differences in flagged figures</h2>{''.join(sections) or '<p>None.</p>'}
</body></html>"""
    (output_folder / 'comparison_report.html').write_text(page)


def rank_by_severity(summary: pd.DataFrame) -> pd.DataFrame:
    """Order the figures from the most to the least severe discrepancy:
    1. flagged figures, by the largest |relative difference| among their significant elements, then by the
       fraction of their elements that differ, then by the smallest q-value;
    2. figures that were compared but not flagged, by their smallest q-value (closest to being flagged first);
    3. figures that could not be compared."""
    s = summary.assign(
        _group=np.where(summary['flagged'], 0, np.where(summary['status'].str.startswith('compared'), 1, 2)),
        _rel=summary['max_abs_rel_diff_significant'].fillna(-1.0),
        _q=summary['min_q'].fillna(np.inf),
    )
    s = s.sort_values(['_group', '_rel', 'frac_elements_significant', '_q'],
                      ascending=[True, False, False, True], kind='stable')
    s = s.drop(columns=['_group', '_rel', '_q']).reset_index(drop=True)
    s.insert(0, 'severity_rank', np.arange(1, len(s) + 1))
    return s


def rank_details(details: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Order the elements by the rank of their figure, then significant elements first, by |relative difference|."""
    if details.empty:
        return details
    rank = summary.set_index('figures')['severity_rank']
    d = details.assign(_rank=details['figures'].map(rank), _abs_rel=details['rel_diff'].abs().fillna(-1.0))
    d = d.sort_values(['_rank', 'significant', '_abs_rel', 'q'], ascending=[True, False, False, True], kind='stable')
    d = d.drop(columns=['_abs_rel']).rename(columns={'_rank': 'figure_severity_rank'})
    return d[['figure_severity_rank'] + [c for c in d.columns if c != 'figure_severity_rank']].reset_index(drop=True)


def _years_text(years) -> str:
    """e.g. [2010, ..., 2019, 2025] -> '2010-2019, 2025'."""
    years = sorted(years)
    if not years:
        return 'none'
    parts, start, prev = [], years[0], years[0]
    for y in years[1:] + [None]:
        if y is not None and y == prev + 1:
            prev = y
            continue
        parts.append(f"{start}-{prev}" if prev > start else f"{start}")
        if y is not None:
            start = prev = y
    return ', '.join(parts)


def run_comparison(rf_a: Path, rf_b: Path, output_folder: Path, resourcefilepath: Path, sections: set,
                   skip_consumables: bool, alpha: float, min_rel_diff: float, test: str):
    output_folder.mkdir(parents=True, exist_ok=True)

    runs_a, runs_b = get_runs(rf_a), get_runs(rf_b)
    runs = sorted(set(runs_a) & set(runs_b))
    if set(runs_a) != set(runs_b):
        print(f"WARNING: different runs in the two jobs ({runs_a} vs {runs_b}); comparing runs {runs} only.")
    if len(runs) < 2:
        sys.exit("Need at least 2 paired runs.")

    bases = [YEARS_BASE] + [b for b in LOG_BASES
                            if b.section in sections and not (skip_consumables and b.name == 'consumables')]
    hsi_tags = set()
    if '3' in sections:
        hsi_tags |= {'fig2', 'fig3'}
    if '5' in sections:
        hsi_tags.add('fig5')

    print(f"Extracting job A: {rf_a}")
    res_a, err_a = extract_job(rf_a, runs, bases, hsi_tags, resourcefilepath)
    print(f"Extracting job B: {rf_b}")
    res_b, err_b = extract_job(rf_b, runs, bases, hsi_tags, resourcefilepath)

    # Years simulated in every run of each job, and in both jobs (the only years compared)
    def years_of(res):
        per_run = [set(s.index) for s in res.get('sim_years', {}).values()]
        return set.intersection(*per_run) if per_run else set()
    years_a, years_b = years_of(res_a), years_of(res_b)
    common_years = years_a & years_b
    if not common_years:
        sys.exit("Could not find any year simulated by both jobs (is tlo.methods.demography.pickle present?).")
    years_note = f"{_years_text(common_years)}"
    for label, own in (('A', years_a), ('B', years_b)):
        if own - common_years:
            years_note += f" (job {label} also has {_years_text(own - common_years)}, not compared)"
    print(f"Years compared: {years_note}")

    families = build_families(sections, skip_consumables, res_a, res_b, common_years)

    summary_rows, detail_frames = [], []
    for fam in families:
        figures = '; '.join(fam.figures)
        unit, scale = unit_of(fam)
        row = dict(section=fam.section, figures=figures, description=fam.description, unit=unit,
                   status='compared',
                   n_elements=0, n_significant=0, flagged=False, max_abs_rel_diff_significant=np.nan,
                   frac_elements_significant=0.0, min_q=np.nan, largest_significant_changes='')
        root = fam.base.split(':')[0]
        if fam.required_years and not fam.required_years <= common_years:
            missing = sorted(fam.required_years - common_years)
            row['status'] = (f"not compared: needs {min(fam.required_years)}-{max(fam.required_years)}, but "
                             f"{_years_text(missing)} not simulated by both jobs")
            summary_rows.append(row)
            continue
        paired_runs = [r for r in runs if r in res_a.get(fam.base, {}) and r in res_b.get(fam.base, {})]
        if len(paired_runs) < 2:
            msgs = sorted({f"job A {m}" for m in err_a.get(fam.base, []) + err_a.get(root, [])}
                          | {f"job B {m}" for m in err_b.get(fam.base, []) + err_b.get(root, [])})
            row['status'] = 'not compared: ' + ('; '.join(msgs[:3]) if msgs else 'no data')
            summary_rows.append(row)
            continue

        a = family_matrix(fam, res_a[fam.base], paired_runs, common_years)
        b = family_matrix(fam, res_b[fam.base], paired_runs, common_years)
        elements = a.index.union(b.index)
        a = a.reindex(elements, fill_value=fam.fill_value) if fam.fill_value is not None else a.reindex(elements)
        b = b.reindex(elements, fill_value=fam.fill_value) if fam.fill_value is not None else b.reindex(elements)
        if fam.fill_value is not None:
            a, b = a.fillna(fam.fill_value), b.fillna(fam.fill_value)

        # Drop elements that are zero or missing in every run of both jobs (nothing to compare)
        keep = ~((a.fillna(0) == 0).all(axis=1) & (b.fillna(0) == 0).all(axis=1))
        a, b = a[keep], b[keep]
        if a.empty:
            row['status'] = 'compared (all elements zero in both jobs)'
            summary_rows.append(row)
            continue

        res = paired_comparison(a, b, test)
        res['q'] = benjamini_hochberg(res['p'].values)
        res['significant'] = (res['q'] < alpha) & (res['rel_diff'].abs() >= min_rel_diff)
        # Express the values on the scale of the plot's axis (relative differences, p and q are unaffected)
        for col in ['mean_A', 'mean_B', 'mean_diff_B_minus_A', 'ci95_low', 'ci95_high']:
            res[col] = res[col] * scale
        res.insert(0, 'element', res.index)
        res.insert(0, 'unit', unit)
        res.insert(0, 'description', fam.description)
        res.insert(0, 'figures', figures)
        res.insert(0, 'section', fam.section)
        detail_frames.append(res.reset_index(drop=True))

        sig = res[res['significant']]
        top = sig.reindex(sig['rel_diff'].abs().sort_values(ascending=False).index).head(3)
        row.update(max_abs_rel_diff_significant=float(sig['rel_diff'].abs().max()) if len(sig) else np.nan,
                   frac_elements_significant=len(sig) / max(int(res['p'].notna().sum()), 1))
        row.update(n_elements=int(res['p'].notna().sum()), n_significant=int(len(sig)), flagged=bool(len(sig) > 0),
                   min_q=float(np.nanmin(res['q'])) if res['q'].notna().any() else np.nan,
                   largest_significant_changes='; '.join(
                       f"{e}: {_pct(r)} (mean A = {ma:.4g}, mean B = {mb:.4g})"
                       for e, r, ma, mb in zip(top['element'], top['rel_diff'], top['mean_A'], top['mean_B'])))
        summary_rows.append(row)

    summary = rank_by_severity(pd.DataFrame(summary_rows))
    summary = summary[[c for c in summary.columns if c != 'unit'] + ['unit']]
    details = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame(
        columns=['section', 'figures', 'description', 'element', 'n_pairs', 'mean_A', 'mean_B', 'mean_diff_B_minus_A',
                 'ci95_low', 'ci95_high', 'rel_diff', 'runs_with_same_sign', 'p', 'q', 'significant'])
    details = rank_details(details, summary)

    summary.to_csv(output_folder / 'comparison_summary.csv', index=False)
    details.to_csv(output_folder / 'comparison_details.csv', index=False)
    header = {'Job A': str(rf_a), 'Job B': str(rf_b), 'Paired runs': ', '.join(map(str, runs)),
              'Years compared': years_note,
              'Test': 'paired t-test' if test == 'ttest' else 'Wilcoxon signed-rank test',
              'Significance': f'q < {alpha} (BH within figure)' + (
                  f' and |relative difference| >= {min_rel_diff:.2%}' if min_rel_diff > 0 else ''),
              'Analysis periods': f'deaths/DALYs by cause {", ".join(sorted({p for _, p in COD_GRAPHS}))}; '
                                  f'health system {HSI_TARGET_PERIOD[0].date()} to {HSI_TARGET_PERIOD[1].date()}'}
    write_report(summary, details, output_folder, header, alpha)

    # Console summary
    compared = summary[summary['status'] == 'compared']
    print(f"\n{int(summary['flagged'].sum())} of {len(compared)} compared figures show a significant difference "
          f"(q < {alpha}):")
    for _, r in summary[summary['flagged']].iterrows():
        print(f"  {r['severity_rank']:>3}. [DIFFERENT] {r['figures']}: {r['n_significant']}/{r['n_elements']} elements "
              f"(min q = {r['min_q']:.3g}); largest: {r['largest_significant_changes']} [{r['unit']}]")
    not_compared = summary[~summary['status'].str.startswith('compared')]
    if len(not_compared):
        print(f"\n{len(not_compared)} figures could not be compared:")
        for _, r in not_compared.iterrows():
            print(f"  {r['figures']}: {r['status']}")
    print(f"\nOutputs written to {output_folder}")
    return summary, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_folder_a", type=Path)
    parser.add_argument("results_folder_b", type=Path)
    parser.add_argument("--output-folder", type=Path, default=None)
    parser.add_argument("--resourcefilepath", type=Path, default=Path('./resources'))
    parser.add_argument("--only", nargs='+', choices=['1', '2', '3', '4', '5'], default=['1', '2', '3', '4', '5'])
    parser.add_argument("--skip-consumables", action='store_true')
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-rel-diff", type=float, default=0.0)
    parser.add_argument("--test", choices=['ttest', 'wilcoxon'], default='ttest')
    args = parser.parse_args()

    run_comparison(
        rf_a=args.results_folder_a,
        rf_b=args.results_folder_b,
        output_folder=args.output_folder or Path('./outputs') / (
            f"comparison_{args.results_folder_a.name}_vs_{args.results_folder_b.name}"),
        resourcefilepath=args.resourcefilepath,
        sections=set(args.only),
        skip_consumables=args.skip_consumables,
        alpha=args.alpha,
        min_rel_diff=args.min_rel_diff,
        test=args.test,
    )
