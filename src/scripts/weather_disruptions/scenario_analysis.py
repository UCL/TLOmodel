from tlo import Date, logging
from tlo.methods import weather_disruptions
from tlo.methods.fullmodel import fullmodel
from tlo.scenario import BaseScenario
from tlo.util import str_to_pandas_date

SSPS = ["ssp126", "ssp245", "ssp585"]
TIERS = ["lowest", "median", "highest"]

BASE = {
    "HealthSystem": {
        "mode_appt_constraints": 1,
        "mode_appt_constraints_postSwitch": 1,
        "cons_availability": "default",
        "beds_availability": "default",
        "equip_availability": "default",
        "use_funded_or_actual_staffing": "actual",
        "policy_name": "Naive",
    },
    "SymptomManager": {
        "spurious_symptoms": True,
    },
}

SCENARIOS = {
    "best_case": {
        "services_affected_precip": "all",
        "scale_factor_prob_disruption": 0.5,
        "scale_factor_reseeking_healthcare_post_disruption": 2.0,
        "delay_in_seeking_care_weather": 14.0,
        "scale_factor_severity_disruption_and_delay": 0.5,
    },
    "baseline": {
        "services_affected_precip": "all",
        "scale_factor_prob_disruption": 1.0,
        "scale_factor_reseeking_healthcare_post_disruption": 1.0,
        "delay_in_seeking_care_weather": 28.0,
        "scale_factor_severity_disruption_and_delay": 1.0,
    },
    "worst_case": {
        "services_affected_precip": "all",
        "scale_factor_prob_disruption": 2.0,
        "scale_factor_reseeking_healthcare_post_disruption": 0.5,
        "delay_in_seeking_care_weather": 60.0,
        "scale_factor_severity_disruption_and_delay": 2.0,
    },
}

# no disruption doesn't depend on SSP or tier, so it only needs one draw
DRAWS = [("no_disruption", {"services_affected_precip": "none"})]

# every SSP x tier x scenario combination
for ssp in SSPS:
    for tier in TIERS:
        for name, params in SCENARIOS.items():
            weather_params = dict(params)
            weather_params["climate_ssp"] = ssp
            weather_params["climate_model_ensemble_model"] = tier
            DRAWS.append((f"{name}_{ssp}_{tier}", weather_params))


class ClimateDisruptionScenarioWBGT(BaseScenario):
    def __init__(self):
        super().__init__()
        self.seed = 0
        self.start_date = Date(2010, 1, 1)
        # keep 2041 for the suspend job so the pickles can be resumed to any date up to 2041
        self.end_date = Date(2041, 1, 1)
        self.pop_size = 100_000
        self.runs_per_draw = 5
        self.number_of_draws = len(DRAWS)

    def add_arguments(self, parser):
        # lets the suspend job run only the first draw
        parser.add_argument("--number-of-draws", type=int)
        # lets the resume job stop early (e.g. 2028 for a test)
        parser.add_argument("--end-date", type=str_to_pandas_date)

    def log_configuration(self):
        return {
            "filename": "climate_disruption_wbgt",
            "directory": "./outputs",
            "custom_levels": {
                "*": logging.WARNING,
                "tlo.methods.demography": logging.INFO,
                "tlo.methods.demography.detail": logging.WARNING,
                "tlo.methods.healthburden": logging.INFO,
                "tlo.methods.healthsystem.summary": logging.INFO,
                "tlo.methods.population": logging.INFO,
                "tlo.methods.weather_disruptions": logging.INFO,
                "tlo.methods.weather_disruptions.summary": logging.INFO,
            },
        }

    def modules(self):
        return fullmodel() + [
            weather_disruptions.WeatherDisruptions(
                weather_event="wbgt",
                # only used for the first load; each draw's SSP/tier replaces them via the rebuild
                climate_ssp="ssp245",
                climate_model_ensemble_model="median",
                year_effective_climate_disruptions=2026,
            )
        ]

    def draw_parameters(self, draw_number, rng):
        return {
            "HealthSystem": dict(BASE["HealthSystem"]),
            "SymptomManager": dict(BASE["SymptomManager"]),
            "WeatherDisruptions": dict(DRAWS[draw_number][1]),
        }

    def draw_name(self, draw_number):
        return DRAWS[draw_number][0]


if __name__ == "__main__":
    from tlo.cli import scenario_run

    scenario_run([__file__])
