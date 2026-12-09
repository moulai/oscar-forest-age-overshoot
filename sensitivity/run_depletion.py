"""Run one member and one arm through the published OSCAR integration loop."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr


EXCHANGES = (
    'D_Fland', 'D_Eluc', 'D_CO2', 'D_Tg', 'rf_NBP', 'rf_NPP', 'rf_HWP_input',
    'rf_forest_W_mean', 'rf_forest_F_mean', 'rf_forest_area_mean',
    'rf_sec_agb_request', 'rf_sec_agb_achieved', 'rf_sec_agb_capacity',
    'rf_sec_agb_shortfall', 'rf_sec_agb_area', 'rf_sec_agb_removed_W', 'rf_sec_agb_removed_F',
    'rf_budget_residual', 'rf_event_count',
)
REQUESTS = ('Q_sec_harvest', 'Q_sec_harvest_by_label')


def track_events(secondary, policy):
    original = secondary.apply_annual_events
    events = []

    def record(state, layout, time, *args, **kwargs):
        result = original(state, layout, time, *args, secondary_depletion_trial=policy, **kwargs)
        if kwargs.get('selection_only'):
            # The historical resolver first previews the common activities.
            return result
        after, ledger = result
        cut = ledger.secondary_depletion_area.values
        for ri in np.flatnonzero(cut.sum(axis=-1) > 0.):
            area = cut[ri]
            ages = ledger.source_age.values
            donor_area = ledger.source_area.values[ri]
            fraction = np.divide(area, donor_area, out=np.zeros_like(area), where=donor_area > 0.)
            events.append({
                'year': int(np.ceil(time)), 'region': layout.regions[ri],
                'depleted_Mha': float(area.sum()),
                'depleted_ge40_Mha': float(area[ages >= 40.].sum()),
                'depleted_ge140_Mha': float(area[ages >= 140.].sum()),
                'removed_W_PgC': float(np.dot(fraction, ledger.source_wood.values[0, ri])),
                'removed_F_PgC': float(np.dot(fraction, ledger.source_other.values[0, ri])),
                'event_budget_residual_PgC': float(ledger.budget_residual.values[0]),
            })
        return after, ledger

    secondary.apply_annual_events = record
    return events


def select(path, member, variables=None):
    with xr.open_dataset(path) as source:
        data = source if variables is None else source[list(variables)]
        return data.isel(config=member).load()


def structure(state):
    area = state.rf_A_forest
    live = state.rf_W_forest + state.rf_F_forest
    age = float(state.year) - area.birth_time
    total_area = area.sum(('forest_class', 'birth_time')) + state.rf_A_primary
    total_live = live.sum(('forest_class', 'birth_time')) + state.rf_W_primary + state.rf_F_primary
    secondary = area.sel(forest_class='secdf', drop=True)
    profiles = {
        'forest_area_Mha': total_area,
        'forest_lt20_Mha': area.where(age < 20., 0.).sum(('forest_class', 'birth_time')),
        'forest_ge140_Mha': area.where(age >= 140., 0.).sum(('forest_class', 'birth_time')) + state.rf_A_primary,
        'secondary_area_Mha': secondary.sum('birth_time'),
        'secondary_ge40_Mha': secondary.where(age >= 40., 0.).sum('birth_time'),
        'forest_live_PgC': total_live,
        'secondary_live_PgC': live.sel(forest_class='secdf', drop=True).sum('birth_time'),
    }
    return xr.Dataset(profiles).expand_dims('year')


def compare_to_published(annual, final, parameters, published, member):
    after_anchor = annual.isel(year=slice(1, None))
    with xr.open_dataset(published / 'annual_summary.nc') as saved:
        expected = saved[list(EXCHANGES)].isel(config=member).sel(year=after_anchor.year).load()
    variables = ('D_Fland', 'D_Eluc', 'D_CO2', 'D_Tg', 'rf_NBP', 'rf_NPP',
                 'rf_sec_agb_achieved', 'rf_sec_agb_capacity', 'rf_sec_agb_area')
    annual_error = {}
    for name in variables:
        result, reference = xr.align(after_anchor[name], expected[name], join='exact')
        reference = reference.transpose(*result.dims)
        np.testing.assert_allclose(result, reference, rtol=5e-11, atol=5e-11, err_msg=name)
        annual_error[name] = float(abs(result - reference).max())
    reference_state = select(published / 'final_state.nc', member)
    state_error = {}
    for name in ('rf_A_forest', 'rf_W_forest', 'rf_F_forest', 'rf_W_nat', 'D_CO2', 'D_Tg'):
        result, reference = xr.align(final[name], reference_state[name], join='exact')
        np.testing.assert_allclose(result, reference, rtol=5e-11, atol=5e-11, err_msg=name)
        state_error[name] = float(abs(result - reference).max())
    reference_parameters = select(published / 'parameters.nc', member)
    for name in parameters.data_vars:
        np.testing.assert_array_equal(parameters[name], reference_parameters[name])
    return {'annual_max_abs': annual_error, 'final_state_max_abs': state_error}


def run(args):
    os.environ["OSCAR_FOREST_PHASE"] = "historical" if args.stage == "historical" else "future"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from oscar._core._model._modules import regional_forest_secondary_carbon as secondary
    from oscar._core._model._modules.regional_forest_age_reference import assemble_native_forest_age_model
    from workflows.prepare_regional_forest_age_inputs import load_runtime_inputs
    from workflows.run_regional_forest_age import diagnostics, drop_prescribed_co2
    from workflows import run_regional_forest_age_future as future

    args.output.mkdir(parents=True, exist_ok=False)
    member = slice(args.position, args.position + 1)
    if args.stage == "historical":
        from depletion_events_historical import apply_annual_events
    else:
        from depletion_events_future import apply_annual_events
    secondary.apply_annual_events = apply_annual_events
    events = track_events(secondary, args.policy)
    history = future.history_directory(args.arm, 'emissions')
    history_report = future.history_report(args.arm, 'emissions')
    maintenance = history_report['configuration']['wood_maintenance_load']
    age_on = args.arm == 'H1'
    _, layout, kernels, _ = load_runtime_inputs(future.INPUTS, births=future.BIRTHS,
        tau_years=2., age_enabled=age_on, member_slice=member, wood_maintenance_load=maintenance)
    if args.stage == 'historical':
        state = select(history / 'checkpoints/state_2010.nc', member)
        parameters = select(history / 'parameters.nc', member)
        with xr.open_dataset(future.INPUTS / 'historical_forcing.nc') as raw:
            forcing = raw.isel(config=member).sel(year=slice(2010, 2022)).load()
        path = future.INPUTS / 'historical_requests/historical_requests.nc'
        with xr.open_dataset(path) as raw:
            requests = raw[list(REQUESTS)].sel(year=forcing.year).load()
        forcing = xr.merge([forcing, requests], join='exact')
        # Match the original historical solver phase boundaries.
        windows = ((2010, 2020), (2020, 2022))
        published = history
        assert state.attrs['run_identity'] == parameters.attrs['run_identity'] == history_report['run_identity']
    else:
        _, state, parameters = future.load_restart(args.arm, member, 'emissions')
        if args.inherited is not None:
            with xr.open_dataset(args.inherited) as saved:
                inherited = saved.load()
            assert int(inherited.year) == 2022
            assert inherited.attrs['trial_policy'] == args.policy
            assert inherited.attrs['trial_arm'] == args.arm
            xr.testing.assert_equal(state.coords.to_dataset(), inherited.coords.to_dataset())
            state = inherited
        forcing, guard = future.resolve_forcing(args.stage, args.arm, args.output, 'emissions')
        if guard.get('working_copy') is not None:
            raise ValueError('The published HL and VL continuations use the uncapped forcing')
        forcing = future.slice_forcing(forcing, member, 2099)
        future.check_restart_anchor(state, forcing, 'emissions')
        windows = ((2022, 2099),)
        published = future.ROOT / 'outputs/age_module/future_emissions' / args.stage / args.arm

    np.testing.assert_array_equal(state.source_config, [args.source_id])
    np.testing.assert_array_equal(state.source_config, parameters.source_config)
    np.testing.assert_array_equal(state.source_config, forcing.source_config)
    layout.validate(state, float(state.year))
    forcing = drop_prescribed_co2(forcing)
    model = assemble_native_forest_age_model(layout, age_production=kernels,
        secondary_agb_events=future.SECONDARY_HARVEST, harvest_projection=secondary.PROJECTION)
    outputs = []
    endpoints = [structure(state)]
    budgets = []
    join = 'inner' if args.stage == 'historical' else 'exact'
    for start, end in windows:
        print(f'Integrating {args.stage} {args.arm} {args.policy} {args.source_id} {start}–{end}', flush=True)
        with xr.set_options(arithmetic_join=join):
            annual, final = model(state, parameters, forcing.sel(year=slice(start, end)),
                dtype=np.float64, var_keep=list(EXCHANGES), keep_prog=False, get_final=True, nt=2, adapt_nt=False)
        budgets.append(diagnostics(state, final, annual))
        outputs.append(annual if not outputs else annual.isel(year=slice(1, None)))
        endpoints.append(structure(final))
        state = final
    annual = xr.concat(outputs, dim='year', join='exact', compat='equals')
    reference = compare_to_published(annual, final, parameters, published, member) if args.policy == 'retain' else None
    final.attrs.update(trial_policy=args.policy, trial_arm=args.arm)
    final.to_netcdf(args.output / 'final_state.nc')
    annual.to_netcdf(args.output / 'annual.nc')
    xr.concat(endpoints, dim='year', join='exact', compat='equals').to_netcdf(args.output / 'endpoints.nc')
    (args.output / 'events.json').write_text(json.dumps(events, indent=2, allow_nan=False) + '\n')
    report = {'stage': args.stage, 'arm': args.arm, 'policy': args.policy, 'source_id': args.source_id,
              'position': args.position, 'inherited_restart': str(args.inherited) if args.inherited else None,
              'history_identity': history_report['run_identity'], 'maintenance': maintenance,
              'windows': windows, 'budgets': budgets, 'published_reproduction': reference}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('historical', 'HL', 'VL'))
    cli.add_argument('arm', choices=('H0', 'H1'))
    cli.add_argument('policy', choices=('retain', 'reset'))
    cli.add_argument('source_id', type=int)
    cli.add_argument('position', type=int)
    cli.add_argument('output', type=Path)
    cli.add_argument('--inherited', type=Path)
    run(cli.parse_args())


if __name__ == '__main__':
    main()
