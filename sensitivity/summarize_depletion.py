"""Reduce the paired emissions-driven trajectories to comparable results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


CASES = (
    ('historical', 5660, 'INDIA+'),
    ('VL', 5660, 'INDIA+'),
    ('VL', 180, 'INDIA+'),
    ('HL', 5972, 'AFRICA'),
    ('HL', 6709, 'AFRICA'),
)
ARMS = ('H0', 'H1')
POLICIES = ('retain', 'reset')
TRAJECTORY_FILES = ('report.json', 'annual.nc', 'endpoints.nc', 'events.json', 'final_state.nc')


def warming(annual, history):
    values = xr.concat([history.D_Tg.sel(year=[2022]), annual.D_Tg.isel(year=slice(1, None))], dim='year')
    return values - history.D_Tg.sel(year=slice(2013, 2022)).mean('year') + 1.15


def last_peak_year(values):
    return int(values.year.values[np.flatnonzero(values.values.ravel() == float(values.max()))[-1]])


def produce(scratch, published, output):
    missing = [
        f'{stage}-{source_id}-{arm}-{policy}/{filename}'
        for stage, source_id, _ in CASES for arm in ARMS for policy in POLICIES
        for filename in TRAJECTORY_FILES
        if not (scratch / f'{stage}-{source_id}-{arm}-{policy}' / filename).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing trial files in {scratch}:\n" + "\n".join(missing))
    runs = []
    paired = []
    yearly = []
    events = []
    checks = {}
    for stage, source_id, focus in CASES:
        metrics = {}
        for arm in ARMS:
            by_policy = []
            for policy in POLICIES:
                key = f'{stage}-{source_id}-{arm}-{policy}'
                directory = scratch / key
                report = json.loads((directory / 'report.json').read_text())
                keys = {'stage': stage, 'source_id': source_id, 'arm': arm, 'policy': policy}
                if any(report.get(field) != value for field, value in keys.items()):
                    raise ValueError(f'Trial report does not identify {key}: {directory / "report.json"}')
                annual = xr.load_dataset(directory / 'annual.nc')
                endpoints = xr.load_dataset(directory / 'endpoints.nc')
                candidate_events = json.loads((directory / 'events.json').read_text())
                checks[key] = report
                events.extend(keys | item for item in candidate_events)
                profile = endpoints.isel(year=-1)
                interval = annual.isel(year=slice(1, None))
                uptake = interval.D_Fland - interval.D_Eluc
                regional = interval.sel(reg_land=focus)
                local_profile = profile.sel(reg_land=focus)
                forest_area = float(profile.forest_area_Mha.sum())
                old_area = float(profile.forest_ge140_Mha.sum())
                local_cut = [item for item in candidate_events if item['region'] == focus]
                obs = keys | {
                    'start': int(annual.year[0]), 'end': int(annual.year[-1]), 'focus_region': focus,
                    'net_uptake_PgC': float(uptake.sum()),
                    'net_uptake_focus_PgC': float(uptake.sel(reg_land=focus).sum()),
                    'net_uptake_elsewhere_PgC': float(uptake.where(uptake.reg_land != focus).sum()),
                    'annual_mean_Tg_end_K': float(interval.D_Tg.isel(year=-1).item()),
                    'annual_mean_CO2_end_ppm': float(interval.D_CO2.isel(year=-1).item()),
                    'achieved_global_PgC': float(interval.rf_sec_agb_achieved.sum()),
                    'achieved_focus_PgC': float(regional.rf_sec_agb_achieved.sum()),
                    'request_focus_PgC': float(regional.rf_sec_agb_request.sum()),
                    'shortfall_focus_PgC': float(regional.rf_sec_agb_shortfall.sum()),
                    'gross_harvest_area_focus_Mha': float(regional.rf_sec_agb_area.sum()),
                    'gross_depletion_area_focus_Mha': sum(item['depleted_Mha'] for item in local_cut),
                    'focus_depletion_years_gt_1_Mha': sum(item['depleted_Mha'] > 1. for item in local_cut),
                    'max_single_year_depletion_focus_Mha': max((item['depleted_Mha'] for item in local_cut), default=0.),
                    'forest_area_end_Mha': forest_area,
                    'old_share_including_unaged_primary_pct': 100. * old_area / forest_area,
                    'young_forest_end_Mha': float(profile.forest_lt20_Mha.sum()),
                    'young_forest_focus_end_Mha': float(local_profile.forest_lt20_Mha.item()),
                    'old_secondary_ge40_focus_end_Mha': float(local_profile.secondary_ge40_Mha.item()),
                    'forest_live_focus_end_PgC': float(local_profile.forest_live_PgC.item()),
                }
                if stage != 'historical':
                    if report['inherited_restart'] is not None:
                        historical = xr.load_dataset(scratch / f'historical-{source_id}-{arm}-{policy}' / 'annual.nc')
                    else:
                        path = published / 'historical_emissions' / arm / 'annual_summary.nc'
                        with xr.open_dataset(path) as saved:
                            historical = saved[['D_Tg']].isel(config=[report['position']]).sel(year=slice(2013, 2022)).load()
                    temperature = warming(annual, historical)
                    obs.update(aligned_peak_C=float(temperature.max()), aligned_peak_year=last_peak_year(temperature),
                               aligned_end_C=float(temperature.sel(year=2099).item()),
                               years_above_1_5_C=int((temperature.isel(year=slice(1, None)) > 1.5).sum()))
                data = xr.Dataset({
                    'net_uptake_PgC_yr': uptake.sum('reg_land'),
                    'net_uptake_focus_PgC_yr': uptake.sel(reg_land=focus, drop=True),
                    'annual_mean_Tg_K': interval.D_Tg,
                    'annual_mean_CO2_ppm': interval.D_CO2,
                    'achieved_focus_PgC_yr': regional.rf_sec_agb_achieved,
                    'request_focus_PgC_yr': regional.rf_sec_agb_request,
                    'harvest_area_focus_Mha_yr': regional.rf_sec_agb_area,
                }).to_dataframe().reset_index()
                yearly.append(data.assign(**keys, focus_region=focus))
                runs.append(obs)
                metrics[(arm, policy)] = obs
                by_policy.append((annual, endpoints, directory))
            base, new = by_policy
            np.testing.assert_allclose(base[1].forest_area_Mha, new[1].forest_area_Mha, rtol=5e-11, atol=5e-11)
            np.testing.assert_array_equal(base[0].rf_sec_agb_request, new[0].rf_sec_agb_request)
            if (stage, source_id) == ('VL', 180):
                assert not candidate_events
                xr.testing.assert_identical(base[0], new[0])
                xr.testing.assert_identical(base[1], new[1])
                with xr.open_dataset(base[2] / 'final_state.nc') as a, xr.open_dataset(new[2] / 'final_state.nc') as b:
                    xr.testing.assert_equal(a, b)

        for quantity in ('net_uptake_PgC', 'annual_mean_Tg_end_K', 'annual_mean_CO2_end_ppm',
                         'aligned_peak_C', 'aligned_end_C', 'years_above_1_5_C'):
            if quantity not in metrics[('H0', 'retain')]:
                continue
            old0, old1 = (metrics[arm, 'retain'][quantity] for arm in ARMS)
            new0, new1 = (metrics[arm, 'reset'][quantity] for arm in ARMS)
            paired.append({'stage': stage, 'source_id': source_id, 'quantity': quantity,
                           'retain_H0': old0, 'reset_H0': new0, 'retain_H1': old1, 'reset_H1': new1,
                           'retain_H1_minus_H0': old1 - old0, 'reset_H1_minus_H0': new1 - new0,
                           'effect_on_H1_minus_H0': (new1 - new0) - (old1 - old0)})

    output.mkdir(exist_ok=False)
    pd.DataFrame(runs).to_csv(output / 'runs.csv', index=False)
    pd.DataFrame(paired).to_csv(output / 'paired.csv', index=False)
    pd.concat(yearly, ignore_index=True).to_csv(output / 'annual.csv', index=False)
    pd.DataFrame(events).to_csv(output / 'events.csv', index=False)
    (output / 'checks.json').write_text(json.dumps(checks, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('trajectory_root', type=Path, help='Directory holding all 20 canonical trajectory folders')
    cli.add_argument('published_age_module', type=Path, help='Baseline and factorial outputs/age_module directory')
    cli.add_argument('output', type=Path, help='New directory for the reduced tables')
    args = cli.parse_args()
    produce(args.trajectory_root, args.published_age_module, args.output)
