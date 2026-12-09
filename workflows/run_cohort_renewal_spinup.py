"""Dynamic PI initialization with the formal primary-forest renewal rule."""

from dataclasses import replace
import hashlib
import json
import resource
import subprocess
import time

import numpy as np

from oscar._core._model._modules.regional_forest_age_reference import (
    build_native_forest_age_model, initialize_native_forest_state, install_preindustrial_baseline,
)
from workflows.prepare_regional_forest_age_inputs import (
    COHORT_RENEWAL_SCHEMA, PI_END_YEAR, PI_START_YEAR, PI_YEARS, cohort_births,
    cohort_renewal_manifest, cohort_wood_maintenance,
)
from workflows.run_regional_forest_age import (
    ROOT, density_window_change, diagnostics, extend_birth_slots, fingerprint, json_write,
    load_runtime_inputs, pi_forcing,
)

RETAINED = ['rf_NBP', 'rf_NPP', 'rf_budget_residual', 'rf_event_count']


def build_pi_model(layout, production, forcing):
    """Keep the annual clock but bypass routing of identically zero land requests."""
    if not np.all(forcing.event_area.values == 0.):
        raise ValueError('Fixed PI intervals require zero land-event requests')
    if tuple(forcing.event.values) != tuple(spec.event_id for spec in layout.events):
        raise ValueError('Fixed PI event labels differ from the native layout')
    model = build_native_forest_age_model(layout, age_production=production)
    land_step = model._land_step

    def advance(state, parameters, drivers, left, right, event):
        updated, exchanges = land_step.step(state, parameters, drivers, left, right, False)
        if event:
            exchanges['rf_event_count'] = exchanges.rf_event_count + 1. / (right-left)
        return updated, exchanges

    model._land_step = replace(land_step, step=advance)
    return model


def run_cohort_spinup(args):
    """Preserve the calendar of every natural birth while advancing fixed PI windows."""
    if args.nt != 2 or args.window_years != 100:
        raise ValueError('The cohort PI spin-up uses two half-steps and 100-year windows')
    selection = slice(args.member_start, args.member_stop)
    maintenance = cohort_wood_maintenance(
        cohort_renewal_manifest(args.inputs), getattr(args, 'wood_maintenance_load', None))
    parameters, base, production, initial_area = load_runtime_inputs(
        args.inputs, births=(), tau_years=args.tau_years,
        age_enabled=args.age_production == 'on', member_slice=selection, wood_maintenance_load=maintenance)
    args.output.mkdir(parents=True)
    config = {key: str(value) if hasattr(value, '__fspath__') else value for key, value in vars(args).items()}
    config.update(production_model=COHORT_RENEWAL_SCHEMA, wood_maintenance_load=maintenance)
    inputs = fingerprint(args.inputs / 'manifest.json')
    code = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    identity = hashlib.sha256(json.dumps({'configuration': config, 'code': code, 'inputs': inputs['sha256']},
                                         sort_keys=True).encode()).hexdigest()
    report = {'status': 'running', 'run_identity': identity, 'configuration': config,
              'source_config': parameters.source_config.values.tolist(), 'members': len(base.members),
              'code_commit': code, 'input_manifest': inputs, 'start_year': PI_START_YEAR, 'end_year': PI_END_YEAR,
              'birth_slots': PI_YEARS, 'windows': []}
    json_write(args.output / 'configuration.json', config)
    json_write(args.output / 'status.json', report)

    start = time.perf_counter()
    state = None
    stable = 0
    try:
        for first in range(PI_START_YEAR, PI_END_YEAR, args.window_years):
            end = first + args.window_years
            layout = replace(base, births=tuple(cohort_births(end)))
            if state is None:
                before = initialize_native_forest_state(layout, initial_area, year=first)
            else:
                before = extend_birth_slots(state, layout, year=first)
            forcing = pi_forcing(layout, first, end)
            model = build_pi_model(layout, production, forcing)
            annual, state = model(before, parameters, forcing, dtype=np.float64,
                                  var_keep=RETAINED, keep_prog=False, get_final=True, nt=args.nt, adapt_nt=False)
            # The checkpoint contains physical restart fields, without unused exchange coordinates.
            state = state[list(model._land_step.states)]
            check = diagnostics(before, state, annual)
            primary_area = state.rf_A_primary + state.rf_A_forest.sel(forest_class=layout.primary_class).sum('birth_time')
            expected_primary = initial_area.sel(luh_class=layout.primary_class, drop=True).broadcast_like(primary_area)
            np.testing.assert_allclose(primary_area, expected_primary, atol=1e-8, rtol=0.)
            scaled, absolute, location = density_window_change(before, state, args.stock_atol, args.stock_rtol)
            stable = stable + 1 if scaled <= 1. else 0
            record = dict(start=first, end=end, elapsed_seconds=time.perf_counter()-start,
                          maximum_normalized_density_change=scaled,
                          maximum_density_change_PgC_per_Mha=absolute, maximum_normalized_change_location=location,
                          **check)
            report['windows'].append(record)
            with (args.output / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
            json_write(args.output / 'status.json', report)
            print(json.dumps(record), flush=True)
        if stable < 2:
            raise ValueError('The mature PI reference has not stabilized over two consecutive windows')
        baseline = install_preindustrial_baseline(parameters, state, layout)
        ratio = (annual.rf_NPP.sel(bio_land='Forest').isel(year=-1).sum('reg_land')
                 / (baseline.npp_pi * baseline.Aland_pi).sel(bio_land='Forest').sum('reg_land'))
        for name, dataset in (('baseline_parameters.nc', baseline), ('final_state.nc', state),
                              ('final_window_summary.nc', annual)):
            dataset.attrs.update(run_identity=identity, production_model=COHORT_RENEWAL_SCHEMA)
            dataset.to_netcdf(args.output / name)
        report.update(status='passed_dynamic_spinup', years=PI_YEARS, consecutive_stable_windows=stable,
                      mean_forest_npp_relative_to_mature_pi=float(ratio.mean()),
                      elapsed_seconds=time.perf_counter()-start,
                      peak_resident_memory_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
        json_write(args.output / 'report.json', report)
        json_write(args.output / 'status.json', report)
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}', elapsed_seconds=time.perf_counter()-start)
        json_write(args.output / 'status.json', report)
        raise
