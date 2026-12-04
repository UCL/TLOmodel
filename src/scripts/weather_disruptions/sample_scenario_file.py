from tlo import Date, logging
from tlo.methods.fullmodel import fullmodel
from tlo.scenario import BaseScenario
from tlo.methods import weather_disruptions

YEAR_OF_CHANGE = 2025

baseline_params = {
    "HealthSystem": {
        "mode_appt_constraints": 1,
        "mode_appt_constraints_postSwitch": 1,
        "cons_availability": "default",
        "cons_availability_postSwitch": "default",
        "year_cons_availability_switch": YEAR_OF_CHANGE,
        "beds_availability": "default",
        "equip_availability": "default",
        "equip_availability_postSwitch": "default",
        "year_equip_availability_switch": YEAR_OF_CHANGE,
        "use_funded_or_actual_staffing": "actual",
        "scale_to_effective_capabilities": False,
        "policy_name": "Naive",
        "tclose_overwrite": 1000,
    },
    "SymptomManager": {
        "spurious_symptoms": True,
    },
}


class ClimateDisruptionScenario(BaseScenario):
    def __init__(self):
        super().__init__()
        self.seed = 0
        self.start_date = Date(2010, 1, 1)
        self.end_date = Date(2028, 1, 1)      # 2 years of disruption is enough to test
        self.pop_size = 5000                   # more HSIs per facility-month
        self.runs_per_draw = 1
        self._parameter_grid = baseline_params
        self.number_of_draws = 1

    def log_configuration(self):
        return {
            "filename": "climate_disruption_scenario_wbgt_test",
            "directory": "./outputs",
            "custom_levels": {
                "*": logging.WARNING,
                "tlo.methods.demography": logging.INFO,
                "tlo.methods.demography.detail": logging.WARNING,
                "tlo.methods.healthburden": logging.INFO,
                "tlo.methods.healthsystem.summary": logging.INFO,
                "tlo.methods.weather_disruptions": logging.INFO,
                "tlo.methods.weather_disruptions.summary": logging.INFO,
                "tlo.methods.population": logging.INFO,
                "tlo.methods.weather_disruptions": logging.INFO,
                "tlo.methods.weather_disruptions.summary": logging.INFO,
            },
        }

    def modules(self):
        return fullmodel() + [
            weather_disruptions.WeatherDisruptions(
                weather_event="wbgt",
                climate_ssp="ssp245",
                climate_model_ensemble_model="median",
                services_affected_precip="all",
                year_effective_climate_disruptions=2026,   # 2025 is silently raised to 2026 anyway
                detailed_disruption_logging=True,           # per-event p, mu_baseline, mu_wbgt, WBGT value
                scale_factor_prob_disruption=1000,          # stress test: any p > 0 becomes 1
                # default_disruption_service="all",         # optional: make every HSI eligible
            )
        ]

if __name__ == "__main__":
    from tlo.cli import scenario_run

    scenario_run([__file__])
