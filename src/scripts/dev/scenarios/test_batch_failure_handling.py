"""
A tiny scenario to check that Azure Batch tasks report failures correctly.

* Draw 0 completes normally: the task should succeed.
* Draw 1 raises an error partway through the simulation: the task should be marked as failed, and the raw log written
  up to that point should still be saved to the file share.

Run on the batch system using:
```tlo batch-submit src/scripts/dev/scenarios/test_batch_failure_handling.py```
"""

from tlo import Date, Module, Parameter, Types, logging
from tlo.events import Event, PopulationScopeEventMixin
from tlo.methods import demography, enhanced_lifestyle
from tlo.scenario import BaseScenario


class FailPartway(Module):
    """Raises an error partway through the simulation"""

    INIT_DEPENDENCIES = frozenset(['Demography'])

    PARAMETERS = {
        'should_fail': Parameter(Types.BOOL, 'Whether to raise an error partway through the simulation'),
    }

    def read_parameters(self, data_folder):
        self.parameters['should_fail'] = False

    def initialise_population(self, population):
        pass

    def initialise_simulation(self, sim):
        if self.parameters['should_fail']:
            sim.schedule_event(RaiseErrorEvent(self), Date(2010, 4, 1))

    def on_birth(self, mother_id, child_id):
        pass


class RaiseErrorEvent(Event, PopulationScopeEventMixin):
    def apply(self, target):
        raise RuntimeError('Deliberate failure to test error handling in Batch tasks')


class TestBatchFailureHandling(BaseScenario):
    def __init__(self):
        super().__init__()
        self.seed = 0
        self.start_date = Date(2010, 1, 1)
        self.end_date = Date(2010, 7, 1)
        self.pop_size = 100
        self.number_of_draws = 2
        self.runs_per_draw = 1

    def log_configuration(self):
        return {
            'filename': 'test_batch_failure_handling',
            'directory': './outputs',
            'custom_levels': {
                '*': logging.INFO,
            }
        }

    def modules(self):
        return [
            demography.Demography(),
            enhanced_lifestyle.Lifestyle(),
            FailPartway(),
        ]

    def draw_parameters(self, draw_number, rng):
        return {
            'FailPartway': {
                'should_fail': [False, True][draw_number],
            },
        }


if __name__ == '__main__':
    from tlo.cli import scenario_run

    scenario_run([__file__])
