
import mnh_longitudinal_calibration

# This script runs the files which output calibration plots for the maternal and perinatal health modules
pop_size='150K',
outputspath ='./outputs/mm2908@ic.ac.uk/'
sim_years=list(range(2010, 2021))

mnh_longitudinal_calibration.output_incidence_for_calibration(
        scenario_filename="long_run_all_diseases-2026-11-24T155640Z.py",
        pop_size=pop_size,
        outputspath=outputspath,
        sim_years=sim_years,
    )


