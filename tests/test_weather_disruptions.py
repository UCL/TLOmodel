import os
from pathlib import Path

import pandas as pd
import pytest

from tlo import Date, Module, Simulation, logging
from tlo.analysis.utils import parse_log_file
from tlo.events import IndividualScopeEventMixin
from tlo.methods import (
    Metadata,
    demography,
    enhanced_lifestyle,
    healthseekingbehaviour,
    healthsystem,
    symptommanager,
    weather_disruptions,
)
from tlo.methods.hsi_event import HSI_Event

resourcefilepath = Path(os.path.dirname(__file__)) / "../resources"

start_date = Date(2010, 1, 1)
end_date = Date(2026, 1, 2)
popsize = 200

# settings used by every simulation in this file - set these to match your runs
WBGT_SETTINGS = dict(
    weather_event="wbgt",
    climate_ssp="ssp245",
    climate_model_ensemble_model="median",
)

"""
Test whether the WeatherDisruptions module is behaving as expcted.
 """


def check_dtypes(simulation):
    # check types of columns
    df = simulation.population.props
    orig = simulation.population.new_row
    assert (df.dtypes == orig.dtypes).all()


@pytest.fixture
def weather_disruption_sim(seed, tmpdir):
    """Shared simulation setup for weather disruption tests."""

    class DummyHSI(HSI_Event, IndividualScopeEventMixin):
        def __init__(self, module, person_id):
            super().__init__(module, person_id=person_id)
            self.TREATMENT_ID = "DummyHSI"
            self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({})
            self.ACCEPTED_FACILITY_LEVEL = "1a"

        def apply(self, person_id, squeeze_factor):
            pass

    class DummyModule(Module):
        def read_parameters(self, data_folder):
            pass

        def initialise_population(self, population):
            pass

        def initialise_simulation(self, sim):
            sim.modules["HealthSystem"].schedule_hsi_event(
                DummyHSI(self, person_id=0),
                topen=sim.date,
                tclose=None,
                priority=1,
            )

    log_config = {
        "filename": "log",
        "directory": tmpdir,
        "custom_levels": {
            "tlo.methods.healthsystem": logging.DEBUG,
            "tlo.methods.weather_disruptions": logging.INFO,
        },
    }

    sim = Simulation(
        start_date=Date(2026, 1, 1), seed=seed, log_config=log_config,
        resourcefilepath=resourcefilepath
    )

    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(
            mode_appt_constraints=1,
            capabilities_coefficient=10000.0,  # ensures events are never hindered by lack of capabilities
            cons_availability="all",
        ),
        healthseekingbehaviour.HealthSeekingBehaviour(
            force_any_symptom_to_lead_to_healthcareseeking=True
        ),
        symptommanager.SymptomManager(),
        weather_disruptions.WeatherDisruptions(
            **WBGT_SETTINGS,
            services_affected_precip="all",
            year_effective_climate_disruptions=2026,
            scale_factor_prob_disruption=1.0,
            delay_in_seeking_care_weather=28.0,
            scale_factor_severity_disruption_and_delay=1.0,
            scale_factor_reseeking_healthcare_post_disruption=1.0,
            prop_supply_side_disruptions=0.0,
            scale_factor_appointment_urgency=1.0,
        ),
        DummyModule(),
        check_all_dependencies=False,
    )

    sim.make_initial_population(n=100)

    return sim


def _make_always_disrupted_once(sim):
    """Ensures that with high p(disruptions), there is only one
    HSI disrupted (otherwise it is always delayed and never runs)"""
    disruption_fired = [False]

    def always_disrupted_once(hsi_event_item, current_date):
        if disruption_fired[0]:
            return False, False  # is not fired, also not supply side
        # rest is just handling disruption
        disruption_fired[0] = True
        wd = sim.modules["WeatherDisruptions"]
        district = sim.population.props.at[
            hsi_event_item.hsi_event.target, "district_of_residence"
        ]
        treatment_id = getattr(hsi_event_item.hsi_event, "TREATMENT_ID", "unknown")
        is_supply_side = wd._handle_disruption(
            hsi_event_item=hsi_event_item,
            prob_disruption=1.0,
            current_date=current_date,
            facility_id="test_facility",
            district=str(district),
            treatment_id=str(treatment_id),
        )
        return True, is_supply_side

    return always_disrupted_once


def test_weather_disruption_delays_hsi_by_correct_days(weather_disruption_sim):
    """When an HSI is delayed by weather, it runs exactly `delay` days later
    (prob_disruption = 1, priority = 1, all scale factors = 1), and is logged once."""
    sim = weather_disruption_sim
    wd = sim.modules["WeatherDisruptions"]
    wd.check_hsi_for_disruption = _make_always_disrupted_once(sim)

    expected_delay = int(
        wd.parameters["delay_in_seeking_care_weather"]
        * wd.parameters["scale_factor_severity_disruption_and_delay"]
    )
    expected_run_date = sim.start_date + pd.DateOffset(days=expected_delay)
    sim.simulate(end_date=expected_run_date + pd.DateOffset(days=5))

    log = parse_log_file(sim.log_filepath, level=logging.DEBUG)["tlo.methods.healthsystem"]["HSI_Event"]
    dummy_log = log[log["TREATMENT_ID"] == "DummyHSI"]

    assert len(dummy_log) == 2  # the delayed attempt (did_run=False), then the run
    assert not bool(dummy_log["did_run"].iloc[0])
    assert dummy_log["date"].iloc[0] == sim.start_date
    assert bool(dummy_log["did_run"].iloc[1])
    assert dummy_log["date"].iloc[1] == expected_run_date

def test_weather_disruption_delayed_log_entry(weather_disruption_sim):
    """Tests logging of weather-delayed HSIs"""
    sim = weather_disruption_sim
    sim.modules["WeatherDisruptions"].check_hsi_for_disruption = _make_always_disrupted_once(sim)

    sim.simulate(end_date=sim.start_date + pd.DateOffset(days=40))

    log = parse_log_file(sim.log_filepath)["tlo.methods.weather_disruptions.summary"]
    delayed_log = log["Weather_delayed_HSI_Event_full_info"]

    assert len(delayed_log) == 1
    assert delayed_log["TREATMENT_ID"].iloc[0] == "DummyHSI"
    assert delayed_log["Person_ID"].iloc[0] == 0
    assert delayed_log["RealFacility_ID"].iloc[0] == "test_facility"


def test_weather_disruption_cancelled_log_entry(weather_disruption_sim):
    """Tests logging of weather-cancelled HSIs"""

    sim = weather_disruption_sim
    sim.modules["WeatherDisruptions"].check_hsi_for_disruption = _make_always_disrupted_once(sim)
    sim.modules["WeatherDisruptions"]._determine_rescheduling = lambda hsi_event_item: False

    sim.simulate(end_date=sim.start_date + pd.DateOffset(days=40))

    log = parse_log_file(sim.log_filepath)["tlo.methods.weather_disruptions.summary"]
    cancelled_log = log["Weather_cancelled_HSI_Event_full_info"]

    assert len(cancelled_log) == 1
    assert cancelled_log["TREATMENT_ID"].iloc[0] == "DummyHSI"
    assert cancelled_log["RealFacility_ID"].iloc[0] == "test_facility"


def test_weather_disruption_monthly_log(weather_disruption_sim):
    sim = weather_disruption_sim
    sim.modules["WeatherDisruptions"].check_hsi_for_disruption = _make_always_disrupted_once(sim)
    sim.modules["WeatherDisruptions"]._determine_rescheduling = lambda hsi_event_item: False

    sim.simulate(end_date=sim.start_date + pd.DateOffset(days=40))

    log = parse_log_file(sim.log_filepath)["tlo.methods.weather_disruptions.summary"]
    monthly_log = log["weather_disruptions_monthly"]

    assert len(monthly_log) >= 1
    assert (monthly_log["hsi_total"] == monthly_log["delayed"] + monthly_log["cancelled"]).all()
    assert (monthly_log["supply_side"] == 0).all()


## Test facility assignment
@pytest.fixture(scope="module")
def demography_sim(seed=0):
    sim = Simulation(start_date=Date(2010, 1, 1), seed=seed, resourcefilepath=resourcefilepath)
    sim.register(demography.Demography())
    sim.make_initial_population(n=5000)  # large enough to get variety
    sim.simulate(end_date=Date(2010, 1, 1))
    return sim


def test_facility_assignment_varies_within_district(demography_sim):
    """People in the same district should not all be sent to the same facility,
    unless that district genuinely only has one facility at that level."""
    df = demography_sim.population.props
    alive = df[df["is_alive"]]
    demog = demography_sim.modules["Demography"]
    facility_info = demog.parameters["facilities_info"].copy()
    FACILITY_TYPES = {
        "level_1a": ["Dispensary", "Clinic", "Health Centre"],
        "level_1b": ["Rural/Community Hospital"],
    }
    CITY_TO_DISTRICT = {
        "Blantyre City": "Blantyre",
        "Lilongwe City": "Lilongwe",
        "Zomba City": "Zomba",
        "Mzuzu City": "Mzimba",
    }

    for level, ftypes in FACILITY_TYPES.items():
        relevant = facility_info[facility_info["facility_type"].isin(ftypes)]
        for district, group in alive.groupby("district_of_residence"):
            if len(group) < 10:
                continue
            lookup = CITY_TO_DISTRICT.get(district, district)
            n_facilities = relevant[relevant["district"] == lookup]["Fname"].nunique()
            if n_facilities <= 1:
                continue  # only one facility exists — variation impossible, skip
            n_unique = group[level].nunique()
            assert n_unique > 1, (
                f"Level '{level}', district '{district}': all {len(group)} people "
                f"assigned to the same facility despite {n_facilities} available"
            )


def test_facility_assignment_district_alignment(demography_sim):
    """Facility assigned should be in the individual's district.
    Only checked for level_1a and level_1b — District and Central Hospitals
    (level_2, level_3) are regional facilities."""
    df = demography_sim.population.props
    alive = df[df["is_alive"]]
    demog = demography_sim.modules["Demography"]

    facility_info = demog.parameters["facilities_info"].copy()
    FACILITY_DISTRICT_MAP = {  # some misspellings/divisions
        "Blanytyre": "Blantyre",
        "Mzimba North": "Mzimba",
        "Mzimba South": "Mzimba",
        "Nkhatabay": "Nkhata Bay",
    }
    CITY_TO_DISTRICT = {
        "Blantyre City": "Blantyre",
        "Lilongwe City": "Lilongwe",
        "Zomba City": "Zomba",
        "Mzuzu City": "Mzimba",
    }
    facility_info["district"] = facility_info["district"].replace(FACILITY_DISTRICT_MAP)
    fname_to_district = facility_info.drop_duplicates("Fname").set_index("Fname")["district"].to_dict()
    LEVEL_TYPES = {  # must match Demography.assign_closest_facility_level
        "level_1a": ["Dispensary", "Clinic", "Health Centre"],
        "level_1b": ["Rural/Community Hospital"],
    }
    for level, ftypes in LEVEL_TYPES.items():
        has_level = set(facility_info.loc[facility_info["facility_type"].isin(ftypes), "district"])
        mismatches = 0
        total = 0
        for _, row in alive[["district_of_residence", level]].dropna().iterrows():
            expected = CITY_TO_DISTRICT.get(row["district_of_residence"], row["district_of_residence"])
            if expected not in has_level:
                continue  # no facility at this level in the district: assigned within the region by design
            facility_district = fname_to_district.get(row[level])
            if facility_district is not None:
                total += 1
                if facility_district != expected:
                    mismatches += 1
        mismatch_rate = mismatches / total if total > 0 else 0
        assert mismatch_rate < 0.05, (
            f"Level '{level}': {mismatch_rate:.1%} of assignments are cross-district "
            f"({mismatches}/{total})"
        )


# Test linear model
def _make_weather_disruptions_sim_for_probs():
    """Minimal simulation with WeatherDisruptions registered for probability tests."""

    sim = Simulation(
        start_date=Date(2026, 1, 1),
        seed=0,
        resourcefilepath=resourcefilepath,
    )

    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(
            mode_appt_constraints=1,
            cons_availability="all",
        ),
        healthseekingbehaviour.HealthSeekingBehaviour(),
        symptommanager.SymptomManager(),
        weather_disruptions.WeatherDisruptions(
            **WBGT_SETTINGS,
            services_affected_precip="all",
            year_effective_climate_disruptions=2026,
        ),
        check_all_dependencies=False,
    )

    sim.make_initial_population(n=100)
    sim.simulate(end_date=Date(2026, 1, 2))
    return sim


def test_disruption_probabilities_not_all_zero():
    """Ensures linear model is returning non-zero probabilities"""
    sim = _make_weather_disruptions_sim_for_probs()
    wd = sim.modules["WeatherDisruptions"]
    probs = wd.parameters["projected_weather_disruptions"]["disruption"]
    assert probs.sum() > 0


def test_disruption_probabilities_vary_by_facility():
    """Ensures linear model is returning different probabilities for each facility"""
    sim = _make_weather_disruptions_sim_for_probs()
    wd = sim.modules["WeatherDisruptions"]
    df = wd.parameters["projected_weather_disruptions"]
    d25 = df[df["year"] == 2026]
    mean_by_facility = d25.groupby("RealFacility_ID")["disruption"].mean()
    assert mean_by_facility.nunique() > 1


def test_disruption_probabilities_vary_by_month():
    """Ensures linear model returns different probabilities across months."""
    sim = _make_weather_disruptions_sim_for_probs()
    wd = sim.modules["WeatherDisruptions"]
    df = wd.parameters["projected_weather_disruptions"]
    d25 = df[df["year"] == 2026]
    varies = d25.groupby("RealFacility_ID")["disruption"].nunique()
    assert (varies > 1).any(), "no facility varies by month — monthly signal missing"


def test_disruption_probabilities_cover_all_months():
    """Ensures linear model is returning different probabilities for all months"""

    sim = _make_weather_disruptions_sim_for_probs()
    wd = sim.modules["WeatherDisruptions"]
    df = wd.parameters["projected_weather_disruptions"]
    months = df[df["year"] == 2026]["month"].unique()
    assert set(months) == set(range(1, 13))


def test_disruption_probabilities_cover_expected_years():
    """Ensures linear model is returning different probabilities for all years"""
    sim = _make_weather_disruptions_sim_for_probs()
    wd = sim.modules["WeatherDisruptions"]
    df = wd.parameters["projected_weather_disruptions"]
    assert df["year"].min() <= 2026
    assert df["year"].max() >= 2040

def test_disruption_probabilities_bounded():
    """Every disruption probability used at runtime must be a number in [0, 1]."""
    sim = _make_weather_disruptions_sim_for_probs()
    wd = sim.modules["WeatherDisruptions"]
    df = wd.parameters["projected_weather_disruptions"]

    bad = df[df["disruption"].isna() | ~df["disruption"].between(0, 1)]

    assert bad.empty, f"{len(bad)} invalid rows:\n{bad.head(20)}"

# Test parameter setting and delays
def _make_scale_factor_sim(seed, scale_factor, n_pop=1000):
    """Allows testing of scale factor."""

    class DummyHSI(HSI_Event, IndividualScopeEventMixin):
        def __init__(self, module, person_id):
            super().__init__(module, person_id=person_id)
            self.TREATMENT_ID = "DummyHSI"
            self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({})
            self.ACCEPTED_FACILITY_LEVEL = "1a"

        def apply(self, person_id, squeeze_factor):
            pass

    class DummyModule(Module):
        def read_parameters(self, data_folder):
            pass

        def initialise_population(self, population):
            pass

        def initialise_simulation(self, sim):
            for person_id in range(n_pop):
                sim.modules["HealthSystem"].schedule_hsi_event(
                    DummyHSI(self, person_id=person_id),
                    topen=sim.date,
                    tclose=None,
                    priority=1,
                )

    sim = Simulation(
        start_date=Date(2026, 1, 1),
        seed=seed,
        resourcefilepath=resourcefilepath,
    )

    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(
            mode_appt_constraints=1,
            capabilities_coefficient=10000.0,
            cons_availability="all",
        ),
        healthseekingbehaviour.HealthSeekingBehaviour(
            force_any_symptom_to_lead_to_healthcareseeking=True
        ),
        symptommanager.SymptomManager(),
        weather_disruptions.WeatherDisruptions(
            **WBGT_SETTINGS,
            services_affected_precip="all",
            year_effective_climate_disruptions=2026,
            scale_factor_prob_disruption=scale_factor,
            delay_in_seeking_care_weather=1.0,
            scale_factor_severity_disruption_and_delay=1.0,
            scale_factor_reseeking_healthcare_post_disruption=1.0,
            prop_supply_side_disruptions=0.0,
            scale_factor_appointment_urgency=1.0,
        ),
        DummyModule(),
        check_all_dependencies=False,
    )

    sim.make_initial_population(n=n_pop)

    n_checks = [0]

    # Bypass facility lookup so disruptions actually fire.
    # Use the facility-month with the largest disruption, so the scale factor has something to scale.
    def check_with_real_prob(hsi_event_item, current_date):
        n_checks[0] += 1
        wd = sim.modules["WeatherDisruptions"]
        table = wd.parameters["projected_weather_disruptions"]
        row = table.loc[table["disruption"].idxmax()]
        prob = wd._get_disruption_probability(
            facility_id=row["RealFacility_ID"],
            year=row["year"],
            month=row["month"],
            service=row["service"],
        )
        if prob == 0.0 or wd.rng.binomial(1, prob) == 0:
            return False, False
        district = sim.population.props.at[hsi_event_item.hsi_event.target, "district_of_residence"]
        treatment_id = getattr(hsi_event_item.hsi_event, "TREATMENT_ID", "unknown")
        is_supply_side = wd._handle_disruption(
            hsi_event_item=hsi_event_item,
            prob_disruption=prob,
            current_date=current_date,
            facility_id="test_facility",
            district=str(district),
            treatment_id=str(treatment_id),
        )
        return True, is_supply_side

    sim.modules["WeatherDisruptions"].check_hsi_for_disruption = check_with_real_prob

    sim.simulate(end_date=Date(2026, 1, 3))
    return sim.modules["WeatherDisruptions"]._disruptions_hsi_total_count, n_checks[0]


def test_scale_factor_prob_disruption_scales_probability(seed):
    """Check that a larger scale factor produces more disruptions."""
    disruptions_low, _ = _make_scale_factor_sim(seed, scale_factor=0)
    disruptions_high, _ = _make_scale_factor_sim(seed, scale_factor=100.0)

    assert disruptions_high > disruptions_low, (
        f"A larger scale factor should increase disruptions: "
        f"got {disruptions_low} at scale=0, {disruptions_high} at scale=100"
    )


def test_scale_factor_prob_disruption_capped_at_1(seed):
    """With a huge scale factor, p is capped at 1: every check disrupts, and never more than
    one disruption per check. HSIs are rescheduled and re-checked, so the bound is the number
    of checks, not the number of HSIs. (An uncapped p > 1 would make rng.binomial raise.)"""
    disruptions, n_checks = _make_scale_factor_sim(seed, scale_factor=1000.0, n_pop=500)

    assert n_checks > 0
    assert disruptions == n_checks, (
        f"{disruptions} disruptions from {n_checks} checks — expected p capped at exactly 1"
    )


def test_time_sensitive_hsi_cancelled_if_delay_passes_deadline(weather_disruption_sim, monkeypatch):
    """Time-sensitive HSIs keep their tclose; if the delay (28 days) passes it
    (default 7-day window), the HSI is cancelled rather than rescheduled."""
    monkeypatch.setattr(weather_disruptions, "TIME_SENSITIVE_MODULES", {"DummyModule"})
    sim = weather_disruption_sim
    sim.modules["WeatherDisruptions"].check_hsi_for_disruption = _make_always_disrupted_once(sim)

    sim.simulate(end_date=sim.start_date + pd.DateOffset(days=40))

    log = parse_log_file(sim.log_filepath)["tlo.methods.weather_disruptions.summary"]
    assert len(log["Weather_cancelled_HSI_Event_full_info"]) == 1
    assert "Weather_delayed_HSI_Event_full_info" not in log


def test_time_sensitive_hsi_delayed_if_within_deadline(weather_disruption_sim, monkeypatch):
    """Time-sensitive HSIs whose delay (3 days) stays inside the window are still rescheduled."""
    monkeypatch.setattr(weather_disruptions, "TIME_SENSITIVE_MODULES", {"DummyModule"})
    sim = weather_disruption_sim
    sim.modules["WeatherDisruptions"].parameters["delay_in_seeking_care_weather"] = 3.0
    sim.modules["WeatherDisruptions"].check_hsi_for_disruption = _make_always_disrupted_once(sim)

    sim.simulate(end_date=sim.start_date + pd.DateOffset(days=40))

    log = parse_log_file(sim.log_filepath)["tlo.methods.weather_disruptions.summary"]
    assert len(log["Weather_delayed_HSI_Event_full_info"]) == 1
    assert "Weather_cancelled_HSI_Event_full_info" not in log


## Mode 2 test

def _run_mode2_sim_with_disruption_type(seed, tmpdir, prop_supply_side, n_pop=200):
    """Run mode 2 simulation with controlled supply/demand side disruptions.
    Returns mean Frac_Time_Used_Overall from the Capacity log."""

    class DummyHSI(HSI_Event, IndividualScopeEventMixin):
        def __init__(self, module, person_id):
            super().__init__(module, person_id=person_id)
            self.TREATMENT_ID = "DummyHSI"
            self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({"Over5OPD": 1})
            self.ACCEPTED_FACILITY_LEVEL = "1a"

        def apply(self, person_id, squeeze_factor):
            pass

    class DummyModule(Module):
        METADATA = {Metadata.USES_HEALTHSYSTEM}

        def read_parameters(self, data_folder):
            pass

        def initialise_population(self, population):
            pass

        def initialise_simulation(self, sim):
            for person_id in range(n_pop):
                sim.modules["HealthSystem"].schedule_hsi_event(
                    DummyHSI(self, person_id=person_id),
                    topen=sim.date,
                    tclose=None,
                    priority=1,
                )

    log_config = {
        "filename": "log",
        "directory": tmpdir,
        "custom_levels": {
            "tlo.methods.healthsystem": logging.INFO,
            "tlo.methods.weather_disruptions": logging.INFO,
        },
    }

    sim = Simulation(
        start_date=Date(2026, 1, 1), seed=seed, log_config=log_config,
        resourcefilepath=resourcefilepath
    )

    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(
            mode_appt_constraints=2,
            capabilities_coefficient=1.0,  # realistic capabilities so footprint matters
            cons_availability="all",
        ),
        healthseekingbehaviour.HealthSeekingBehaviour(
            force_any_symptom_to_lead_to_healthcareseeking=True
        ),
        symptommanager.SymptomManager(),
        weather_disruptions.WeatherDisruptions(
            **WBGT_SETTINGS,
            services_affected_precip="all",
            year_effective_climate_disruptions=2026,
            scale_factor_prob_disruption=1.0,
            delay_in_seeking_care_weather=1.0,
            scale_factor_severity_disruption_and_delay=1.0,
            scale_factor_reseeking_healthcare_post_disruption=1.0,
            prop_supply_side_disruptions=prop_supply_side,
            scale_factor_appointment_urgency=1.0,
        ),
        DummyModule(),
        check_all_dependencies=False,
    )

    sim.make_initial_population(n=n_pop)

    disruption_count = [0]

    def always_disrupt(hsi_event_item, current_date):
        if disruption_count[0] >= n_pop // 2:  # disrupt half the HSIs
            return False, False
        disruption_count[0] += 1
        wd = sim.modules["WeatherDisruptions"]
        district = sim.population.props.at[
            hsi_event_item.hsi_event.target, "district_of_residence"
        ]
        treatment_id = getattr(hsi_event_item.hsi_event, "TREATMENT_ID", "unknown")
        is_supply_side = wd._handle_disruption(
            hsi_event_item=hsi_event_item,
            prob_disruption=1.0,
            current_date=current_date,
            facility_id="test_facility",
            district=str(district),
            treatment_id=str(treatment_id),
        )
        return True, is_supply_side

    sim.modules["WeatherDisruptions"].check_hsi_for_disruption = always_disrupt
    sim.simulate(end_date=Date(2026, 1, 3))

    log = parse_log_file(sim.log_filepath)["tlo.methods.healthsystem"]["Capacity"]
    return log["Frac_Time_Used_Overall"].mean()


def test_mode_2_supply_side_reduces_logged_capacity(seed, tmp_path):
    """Supply-side disruptions should show higher logged capacity utilisation than
    demand-side disruptions, because supply-side updates running_total_footprint."""

    supply_dir = tmp_path / "supply"
    supply_dir.mkdir()
    demand_dir = tmp_path / "demand"
    demand_dir.mkdir()

    frac_used_supply = _run_mode2_sim_with_disruption_type(
        seed, supply_dir, prop_supply_side=1.0
    )
    frac_used_demand = _run_mode2_sim_with_disruption_type(
        seed, demand_dir, prop_supply_side=0.0
    )

    assert frac_used_supply > frac_used_demand, (
        f"Supply-side disruptions should show higher capacity utilisation than demand-side: "
        f"got {frac_used_supply:.3f} (supply) vs {frac_used_demand:.3f} (demand)"
    )


# --- Logging tests that go through the real check_hsi_for_disruption -------------------
# The tests above replace check_hsi_for_disruption, so the hsi_checked counters are
# never exercised. Here only the probability lookup is forced to 1; the service mapping,
# facility gate, counters and logging are all the real code.


def _make_logging_sim(seed, tmpdir, detailed=False, n_pop=200):
    """One DummyHSI (mapped to OPD) for a person whose level_1a facility has WBGT data,
    disrupted with probability 1 every time it is checked."""

    chosen = {}

    class DummyHSI(HSI_Event, IndividualScopeEventMixin):
        def __init__(self, module, person_id):
            super().__init__(module, person_id=person_id)
            self.TREATMENT_ID = "DummyHSI"
            self.EXPECTED_APPT_FOOTPRINT = self.make_appt_footprint({})
            self.ACCEPTED_FACILITY_LEVEL = "1a"

        def apply(self, person_id, squeeze_factor):
            pass

    class DummyModule(Module):
        def read_parameters(self, data_folder):
            pass

        def initialise_population(self, population):
            pass

        def initialise_simulation(self, sim):
            wd = sim.modules["WeatherDisruptions"]
            # the table is normally built by an event on 1 Jan 2026; build it now to pick a facility
            weather_disruptions.WeatherDisruptionsBuildTable(wd).apply(sim.population)
            table = wd.parameters["projected_weather_disruptions"]
            df = sim.population.props
            ok = df.index[df.is_alive & df["level_1a"].isin(set(table["RealFacility_ID"]))]
            assert len(ok) > 0, "no person's level_1a facility is in the disruption table"
            pid = ok[0]
            chosen.update(
                person_id=pid,
                facility=str(df.at[pid, "level_1a"]),
                district=str(df.at[pid, "district_of_residence"]),
            )
            sim.modules["HealthSystem"].schedule_hsi_event(
                DummyHSI(self, person_id=pid), topen=sim.date, tclose=None, priority=1,
            )

    log_config = {
        "filename": "log",
        "directory": tmpdir,
        "custom_levels": {
            "tlo.methods.healthsystem": logging.INFO,
            "tlo.methods.weather_disruptions": logging.INFO,
            "tlo.methods.weather_disruptions.summary": logging.INFO,
        },
    }

    sim = Simulation(
        start_date=Date(2026, 1, 1), seed=seed, log_config=log_config,
        resourcefilepath=resourcefilepath,
    )
    sim.register(
        demography.Demography(),
        enhanced_lifestyle.Lifestyle(),
        healthsystem.HealthSystem(
            mode_appt_constraints=1,
            capabilities_coefficient=10000.0,
            cons_availability="all",
        ),
        healthseekingbehaviour.HealthSeekingBehaviour(
            force_any_symptom_to_lead_to_healthcareseeking=True  # always reschedule
        ),
        symptommanager.SymptomManager(),
        weather_disruptions.WeatherDisruptions(
            **WBGT_SETTINGS,
            services_affected_precip="all",
            year_effective_climate_disruptions=2026,
            treatment_service_mapping={"DummyHSI": "OPD"},
            detailed_disruption_logging=detailed,
            delay_in_seeking_care_weather=28.0,
            scale_factor_severity_disruption_and_delay=1.0,
            scale_factor_reseeking_healthcare_post_disruption=1.0,
            prop_supply_side_disruptions=0.0,
            scale_factor_appointment_urgency=1.0,
        ),
        DummyModule(),
        check_all_dependencies=False,
    )
    sim.make_initial_population(n=n_pop)

    # force disruption on every check; everything else is the real code path
    sim.modules["WeatherDisruptions"]._get_disruption_probability = lambda **kwargs: 1.0

    # ~2 months: the HSI is checked on day 0, rescheduled, then checked again
    sim.simulate(end_date=sim.start_date + pd.DateOffset(days=61))

    log = parse_log_file(sim.log_filepath)["tlo.methods.weather_disruptions.summary"]
    return log, chosen


def test_monthly_log_checked_counters(seed, tmpdir):
    """hsi_checked counts every check, hsi_checked_unique counts the HSI once."""
    log, _ = _make_logging_sim(seed, tmpdir)
    monthly = log["weather_disruptions_monthly"]

    for col in ["hsi_checked", "hsi_checked_unique", "hsi_total", "cancelled", "delayed"]:
        assert col in monthly.columns, f"{col} missing from weather_disruptions_monthly"

    assert monthly["hsi_checked_unique"].sum() == 1
    assert monthly["hsi_checked"].sum() >= 2  # rescheduled, so checked again
    assert (monthly["hsi_checked_unique"] <= monthly["hsi_checked"]).all()
    assert (monthly["hsi_total"] <= monthly["hsi_checked"]).all()
    assert (monthly["hsi_total"] == monthly["hsi_checked"]).all()  # p = 1
    assert (monthly["hsi_total"] == monthly["delayed"] + monthly["cancelled"]).all()


def test_district_and_facility_logs_sum_to_national(seed, tmpdir):
    """Breakdowns by district and by facility|treatment add up to the national counts."""
    log, chosen = _make_logging_sim(seed, tmpdir)
    national = log["weather_disruptions_monthly"].set_index("date")
    by_district = log["weather_disruptions_monthly_by_district"].set_index("date")
    by_fac = log["weather_disruptions_monthly_by_facility_treatment"].set_index("date")

    pairs = [
        ("hsi_checked", "hsi_checked_by_district", "hsi_checked_by_facility_treatment"),
        ("hsi_checked_unique", "hsi_checked_unique_by_district", "hsi_checked_unique_by_facility_treatment"),
        ("hsi_total", "hsi_total_by_district", "hsi_total_by_facility_treatment"),
        ("delayed", "delayed_by_district", "delayed_by_facility_treatment"),
    ]
    for date, row in national.iterrows():
        for nat_col, dist_col, fac_col in pairs:
            assert sum(by_district.at[date, dist_col].values()) == row[nat_col], (date, dist_col)
            assert sum(by_fac.at[date, fac_col].values()) == row[nat_col], (date, fac_col)

    # keys are the person's district and "facility|TREATMENT_ID"
    all_district_keys = set().union(*by_district["hsi_checked_by_district"])
    all_fac_keys = set().union(*by_fac["hsi_checked_by_facility_treatment"])
    assert all_district_keys == {chosen["district"]}
    assert all_fac_keys == {f"{chosen['facility']}|DummyHSI"}


def test_detailed_logging_fields(seed, tmpdir):
    """With detailed logging on, each disrupted HSI carries the model outputs."""
    log, chosen = _make_logging_sim(seed, tmpdir, detailed=True)
    delayed = log["Weather_delayed_HSI_Event_full_info"]

    expected = {
        "TREATMENT_ID", "Person_ID", "priority", "RealFacility_ID",
        "weather_event", "weather_event_value", "pred_baseline", "pred_weather",
        "base_disruption", "district", "is_supply_side", "prob_disruption",
    }
    missing = expected - set(delayed.columns)
    assert not missing, f"missing detailed fields: {missing}"

    assert (delayed["weather_event"] == "wbgt").all()
    assert (delayed["RealFacility_ID"] == chosen["facility"]).all()
    assert (delayed["district"] == chosen["district"]).all()
    assert (delayed["prob_disruption"] == 1.0).all()
    assert delayed[["pred_baseline", "pred_weather", "weather_event_value"]].notna().all().all()


def test_detailed_logging_off_has_basic_fields_only(seed, tmpdir):
    log, _ = _make_logging_sim(seed, tmpdir, detailed=False)
    delayed = log["Weather_delayed_HSI_Event_full_info"]
    assert set(delayed.columns) - {"date"} == {"TREATMENT_ID", "Person_ID", "priority", "RealFacility_ID"}


def test_final_logs_written(seed, tmpdir):
    log, _ = _make_logging_sim(seed, tmpdir)
    for key in [
        "weather_disruptions_final",
        "weather_disruptions_final_by_district",
        "weather_disruptions_final_by_facility_treatment",
    ]:
        assert key in log, f"{key} not logged"
    assert "hsi_checked" in log["weather_disruptions_final"].columns
