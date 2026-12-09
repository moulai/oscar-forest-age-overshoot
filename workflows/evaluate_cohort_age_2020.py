#!/usr/bin/env python3
"""Compare the emissions-driven H1 checkpoint with GAMI v3.1 and FRA 2025."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
YEAR = 2020
REGIONS = ('ROWO', 'AFRICA', 'CHINA+', 'EUROPE', 'INDIA+', 'LATIN_AM',
           'MIDDLE_EAST', 'NORTH_AM', 'PAC_OECD', 'REF_ECON', 'REST_ASIA')
ALL_REGIONS = (*REGIONS, 'GLOBAL')
BANDS = (*[f'{start}-{start + 19}' for start in range(0, 200, 20)], '200-298', '>=299')
EDGES = np.array([*range(20, 201, 20), 299])
STATE_AXES = ('config', 'reg_land')
COHORT_AXES = (*STATE_AXES, 'forest_class', 'birth_time')


def with_global(values):
    return np.concatenate((values, values.sum(axis=1, keepdims=True)), axis=1)


def require_nonnegative(values, label):
    if not np.all(np.isfinite(values) & (values >= 0.)):
        raise ValueError(f'Invalid area or carbon in {label}')
    return values


def reduce_checkpoint(checkpoint, source_config):
    """Read bounded batches and reduce the real cohort stocks and birth times."""
    with xr.open_dataset(checkpoint) as state:
        if state.year.ndim or float(state.year) != YEAR:
            raise ValueError('Expected the actual closing 2020 checkpoint')
        np.testing.assert_array_equal(state.source_config, source_config)
        np.testing.assert_array_equal(state.config, np.arange(len(source_config)))
        np.testing.assert_array_equal(state.reg_land, REGIONS)
        births = state.birth_time.values
        if (not np.all(np.isfinite(births)) or not np.all(np.diff(births) > 0.)
                or not np.all(births % 1. == 0.5)):
            raise ValueError('Expected unique annual birth midpoints in chronological order')
        classes = tuple(state.forest_class.values.tolist())
        primary_index = classes.index('primf') if 'primf' in classes else None
        age = YEAR - births
        band_index = np.searchsorted(EDGES, age, side='right')
        mature = require_nonnegative(state.rf_A_primary.transpose(*STATE_AXES).values, 'rf_A_primary')
        live = sum(require_nonnegative(state[name].transpose(*STATE_AXES).values, name)
                   for name in ('rf_W_primary', 'rf_F_primary'))
        areas = np.zeros((*mature.shape, len(BANDS)))
        aged_primary = np.zeros_like(areas)
        for first in range(0, len(source_config), 25):
            batch = slice(first, first + 25)
            part = state.isel(config=batch)
            cohort_area = require_nonnegative(part.rf_A_forest.transpose(*COHORT_AXES).values, 'rf_A_forest')
            if np.any(cohort_area[..., age < 0.] > 0.):
                raise ValueError('Future birth slots carry forest area in the 2020 checkpoint')
            by_birth = cohort_area.sum(axis=2)
            primary_by_birth = cohort_area[:, :, primary_index] if primary_index is not None else None
            for index in range(len(BANDS)):
                selected = band_index == index
                areas[batch, :, index] = by_birth[..., selected].sum(axis=-1)
                if primary_by_birth is not None:
                    aged_primary[batch, :, index] = primary_by_birth[..., selected].sum(axis=-1)
            for name in ('rf_W_forest', 'rf_F_forest'):
                carbon = require_nonnegative(part[name].transpose(*COHORT_AXES).values, name)
                if np.any(carbon[..., age < 0.] > 0.):
                    raise ValueError('Future birth slots carry living carbon in the 2020 checkpoint')
                live[batch] += carbon.sum(axis=(2, 3))
        identity = state.attrs['run_identity']
    return identity, classes, with_global(areas), with_global(aged_primary), with_global(mature), with_global(live)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float), where=denominator > 0.)


def model_tables(source_config, resolved, aged_primary, mature, live):
    # The comparable distribution uses all forest and adds legacy primary
    # to the terminal class. Separate columns retain that contribution.
    comparable = resolved.copy()
    comparable[..., -1] += mature
    forest = comparable.sum(axis=-1)
    shares = divide(comparable * 100., forest[..., None])
    rows = pd.MultiIndex.from_product([source_config, ALL_REGIONS], names=['source_config', 'region'])
    aggregates = pd.DataFrame({
        'member_position': np.repeat(np.arange(len(source_config)), len(ALL_REGIONS)),
        'forest_area_Mha': forest.ravel(),
        'live_carbon_PgC': live.ravel(),
        'live_density_MgC_ha': divide(live * 1000., forest).ravel(),
        'aged_primary_area_Mha': aged_primary.sum(axis=-1).ravel(),
        'legacy_primary_area_Mha': mature.ravel(),
        'legacy_primary_share_pct': divide(mature * 100., forest).ravel(),
        'young_share_pct': shares[..., 0].ravel(),
        'terminal_share_including_legacy_pct': shares[..., -1].ravel(),
    }, index=rows).reset_index()
    by_age = pd.MultiIndex.from_product([source_config, ALL_REGIONS, BANDS], names=['source_config', 'region', 'age_band'])
    age_table = pd.DataFrame({
        'area_Mha': comparable.ravel(),
        'resolved_age_area_Mha': resolved.ravel(),
        'aged_primary_area_Mha': aged_primary.ravel(),
        'share_total_forest_pct': shares.ravel(),
    }, index=by_age).reset_index()
    return aggregates, age_table, shares


def gami_table(path):
    gami = pd.read_csv(path).rename(columns={'reg_land': 'region'})
    maps = sorted(gami.product_member.unique())
    expected = pd.MultiIndex.from_product([maps, (*REGIONS, 'UNASSIGNED', 'GLOBAL'), BANDS],
                                          names=['product_member', 'region', 'age_band'])
    gami = gami.set_index(expected.names, verify_integrity=True)
    if len(maps) != 20 or len(gami) != len(expected) or not expected.isin(gami.index).all():
        raise ValueError('GAMI v3.1 requires 20 maps, all regional supports and 12 published age classes')
    gami = gami.reindex(expected).reset_index()
    require_nonnegative(gami[['area_Mha', 'forest_area_Mha']].to_numpy(), 'GAMI working areas')
    for _, table in gami.groupby(['product_member', 'region'], sort=False):
        denominator = table.forest_area_Mha.iloc[0]
        if denominator <= 0. or not np.all(table.forest_area_Mha == denominator):
            raise ValueError('Each GAMI map-region must have one positive forest-area denominator')
        np.testing.assert_allclose(table.area_Mha.sum(), denominator, atol=1e-9, rtol=0.)
    gami['share_total_forest_pct'] = gami.area_Mha / gami.forest_area_Mha * 100.
    return gami


def describe(columns, by):
    grouped = columns.groupby(by, sort=False)
    estimators = [('mean', grouped.mean()), ('median', grouped.median()),
                  ('p05', grouped.quantile(0.05)), ('p95', grouped.quantile(0.95)), ('n', grouped.count())]
    return pd.concat([table.add_suffix('_' + name) for name, table in estimators], axis=1)


def resolve_history(checkpoint, report_path):
    report = json.loads(report_path.read_text())
    configuration = report['configuration']
    if (report['status'] != 'passed_historical' or configuration['emissions_driven'] is not True
            or configuration['age_production'] != 'on'):
        raise ValueError('Expected a completed coupled emissions-driven H1 history')
    ensemble = pd.read_csv(ROOT / 'inputs/ensemble/ordered_members.csv')
    source_config = ensemble.source_config.to_numpy()
    if len(source_config) != 500 or not np.array_equal(source_config, report['source_config']):
        raise ValueError('History report lacks the original ordered joint ensemble')
    model_identity, classes, *totals = reduce_checkpoint(checkpoint, source_config)
    if model_identity != report['run_identity']:
        raise ValueError('Checkpoint run identity differs from its H1 report')
    return report, source_config, classes, totals


def run(checkpoint, report_path, references, output):
    if output.exists():
        raise FileExistsError(f'Evaluation destination already exists: {output}')
    report, source_config, classes, totals = resolve_history(checkpoint, report_path)
    model, model_age, shares = model_tables(source_config, *totals)
    gami = gami_table(references / 'gami_v31_age_2020.csv')
    fra = pd.read_csv(references / 'fra2025_2020.csv')
    if set(fra.year) != {YEAR}:
        raise ValueError('FRA reference must use year-2020 rows')
    fra = fra.set_index(['reg_land', 'variable'], verify_integrity=True)
    fa = fra.xs('forest_area_Mha', level='variable').loc[list(ALL_REGIONS)]
    fc = fra.xs('living_carbon_PgC', level='variable').loc[list(ALL_REGIONS)]

    bands = ['area_Mha', 'share_total_forest_pct']
    age_comparison = describe(model_age[['region', 'age_band', *bands]], ['region', 'age_band']).add_prefix('model_')
    gami_age = describe(gami[['region', 'age_band', *bands]], ['region', 'age_band']).add_prefix('gami_')
    age_comparison = age_comparison.join(gami_age)
    age_comparison['mean_share_difference_pp'] = (age_comparison.model_share_total_forest_pct_mean
                                                  - age_comparison.gami_share_total_forest_pct_mean)
    age_mean = gami_age.gami_share_total_forest_pct_mean.unstack('age_band').loc[list(ALL_REGIONS), list(BANDS)]
    distances = np.abs(shares - age_mean.to_numpy()).sum(axis=-1) * 0.5
    model['age_distance_to_gami_mean_pp'] = distances.ravel()

    regional = describe(model.drop(columns=['source_config', 'member_position']), 'region').add_prefix('model_')
    gami_totals = gami.drop_duplicates(['product_member', 'region'])
    regional = regional.join(describe(gami_totals[['region', 'forest_area_Mha']], 'region').add_prefix('gami_'))
    for band, label in ((BANDS[0], 'young'), (BANDS[-1], 'terminal')):
        endpoint = gami_age.xs(band, level='age_band').filter(like='share_total_forest_pct_')
        regional = regional.join(endpoint.rename(columns=lambda name: name.replace('share_total_forest_pct', label + '_share_pct')))
    regional['fra_forest_area_Mha'] = fa.available_subtotal
    regional['fra_live_carbon_available_PgC'] = fc.available_subtotal
    regional['fra_live_carbon_complete_PgC'] = fc.complete_total
    regional['fra_live_forest_area_coverage_fraction'] = fc.forest_area_coverage_fraction
    regional['fra_carbon_missing_country_count'] = fc.missing_country_count
    regional['fra_covered_forest_live_density_MgC_ha'] = divide(
        fc.available_subtotal.to_numpy() * 1000., fc.covered_forest_area_Mha.to_numpy())
    summary = {
        'status': 'complete_cohort_age_2020_evaluation',
        'year': YEAR,
        'checkpoint': str(checkpoint),
        'history_report': str(report_path),
        'model_run_identity': report['run_identity'],
        'model_production': report['configuration'].get('production_model', 'unspecified'),
        'model_members': len(source_config),
        'model_forest_classes': classes,
        'references': str(references),
        'gami_product': 'GAMI v3.1',
        'gami_maps': int(gami.product_member.nunique()),
        'gami_area_support': 'Working minimum compatible 100 m pixel count in each published 1 degree cell',
        'assessment_bands': BANDS,
        'legacy_primary': 'Separate in model regional tables and included in the terminal comparison band',
        'forest_support': 'Each model member and GAMI map uses its own regional or global forest area',
        'fra_living_carbon': 'Reported above- and below-ground living carbon. Incomplete country totals remain null.',
        'global': json.loads(regional.loc['GLOBAL'].to_json(double_precision=12)),
        'regional': json.loads(regional.loc[list(REGIONS)].reset_index().to_json(orient='records', double_precision=12)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f'.{output.name}.') as temp:
        staging = Path(temp)
        model.to_csv(staging / 'model_regional_members_all500.csv', index=False)
        model_age.to_csv(staging / 'model_age_composition_all500.csv.gz', index=False)
        gami.to_csv(staging / 'gami_v31_realizations.csv', index=False)
        fra.reset_index().to_csv(staging / 'fra2025_reported_2020_with_coverage.csv', index=False)
        age_comparison.to_csv(staging / 'age_comparison_2020.csv')
        regional.to_csv(staging / 'regional_display_statistics.csv')
        (staging / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        staging.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--history-report', type=Path, help='Defaults to the report.json in the H1 run directory')
    parser.add_argument('--references', type=Path, default=ROOT / 'inputs/evaluation')
    args = parser.parse_args()
    report = args.history_report or args.checkpoint.parent.parent / 'report.json'
    result = run(args.checkpoint.resolve(), report.resolve(), args.references.resolve(), args.output.resolve())
    print(f"Evaluated {result['model_members']} ordered H1 checkpoint members in {args.output}")


if __name__ == '__main__':
    main()
