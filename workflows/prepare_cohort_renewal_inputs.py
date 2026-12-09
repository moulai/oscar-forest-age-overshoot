#!/usr/bin/env python3
"""Prepare the self-coupled forest-age bundle from the accepted study inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workflows.prepare_regional_forest_age_inputs import (
    COHORT_RENEWAL_INPUTS, COHORT_RENEWAL_SCHEMA, ENVIRONMENT, MEMBER_HASH,
    exact_coordinates, fingerprint,
)

CALIBRATION_CARBON = 0.051845387
WOOD_MAINTENANCE = 0.32
RENEWAL_FRACTION = 0.07
HISTORY_FILES = (
    'primary_parameters.nc', 'land_metadata.nc', 'prehistory_forcing.nc',
    'historical_forcing.nc', 'calibration_environment.nc', 'pi_environment.nc',
)
REQUEST_FILES = ('projection_parameters.nc', 'prehistory_requests.nc', 'historical_requests.nc')
FUTURE_FILES = tuple(
    f'future_{scenario}_{kind}.nc'
    for scenario in ('h', 'hl', 'm', 'vl', 'ln')
    for kind in ('forcing', 'requests')
)


def copy_prepared(source, destination, names, *, include_manifest=False):
    """Retain the published provenance and verify the selected source bytes."""
    manifest = json.loads((source / 'manifest.json').read_text())
    destination.mkdir(parents=True, exist_ok=True)
    copies = {}
    for name in names:
        actual = fingerprint(source / name)
        if actual['sha256'] != manifest['outputs'][name]['sha256']:
            raise ValueError(f'Prepared input changed since publication: {actual["path"]}')
        shutil.copyfile(source / name, destination / name)
        copies[name] = {'size_bytes': actual['size_bytes'], 'sha256': actual['sha256']}
    if include_manifest:
        shutil.copyfile(source / 'manifest.json', destination / 'manifest.json')
    return copies


def prepare(history, requests, future, output):
    from oscar._core._model._modules.regional_forest_age_reference import prepare_native_forest_parameters
    from oscar._core._model._modules.self_coupled_age_production import compute_regional_canopy_timescales

    if output.exists():
        raise FileExistsError(f'Prepared input bundle already exists: {output}')
    sources = {key: fingerprint(path / 'manifest.json')
               for key, path in (('history', history), ('historical_requests', requests), ('future', future))}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.self_coupled_inputs_') as scratch:
        staging = Path(scratch) / 'bundle'
        files = copy_prepared(history, staging, HISTORY_FILES)
        for source, label, names in ((requests, 'historical_requests', REQUEST_FILES),
                                      (future, 'future', FUTURE_FILES)):
            archived = copy_prepared(source, staging / label, names, include_manifest=True)
            files.update({f'{label}/{name}': info for name, info in archived.items()})
            files[f'{label}/manifest.json'] = sources[label]

        primary = xr.load_dataset(staging / 'primary_parameters.nc')
        calibration = xr.load_dataset(staging / 'calibration_environment.nc')
        pi = xr.load_dataset(staging / 'pi_environment.nc')
        exact_coordinates(primary, calibration)
        exact_coordinates(primary, pi)
        ids = np.asarray(primary.source_config, dtype='<i8')
        digest = hashlib.sha256(ids.tobytes()).hexdigest()
        if digest != MEMBER_HASH or not np.array_equal(primary.config, np.arange(500)):
            raise ValueError('Native preparation requires the complete original ordered 500 members')
        if any(not bool((pi[key] == (1. if key == 'r_Pl' else 0.)).all()) for key in ENVIRONMENT):
            raise ValueError('The PI input differs from the fixed preindustrial environment')
        parameters = prepare_native_forest_parameters(primary, calibration)
        tau = compute_regional_canopy_timescales(parameters, calibration, CALIBRATION_CARBON)
        tau = tau.rename('tau_canopy_yr')
        exact_coordinates(primary, tau, ('reg_land',))
        tau.to_netcdf(staging / 'canopy_timescales.nc')
        recorded = fingerprint(staging / 'canopy_timescales.nc')
        files['canopy_timescales.nc'] = {key: recorded[key] for key in ('size_bytes', 'sha256')}
        manifest = {
            'schema': COHORT_RENEWAL_SCHEMA,
            'status': 'prepared_inputs_verified',
            'source_input_manifest_sha256': sources['history']['sha256'],
            'source_manifests': sources,
            'ordered_source_ids_sha256': digest,
            'source_config': ids.tolist(),
            'k_can_pg_mha': CALIBRATION_CARBON,
            'wood_maintenance_load': WOOD_MAINTENANCE,
            'renewal_fraction': RENEWAL_FRACTION,
            'primary_harvest_selection': 'oldest',
            'wood_load_trajectory': 'undisturbed_natural_wood_density',
            'tau_canopy_yr': dict(zip(tau.reg_land.values.tolist(), tau.values.tolist())),
            'outputs': files,
        }
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True, help='Prepared historical drivers and parameters')
    parser.add_argument('--requests', type=Path, required=True, help='Prepared historical secondary harvest')
    parser.add_argument('--future', type=Path, required=True, help='Matched future drivers and requests')
    parser.add_argument('--output', type=Path, default=COHORT_RENEWAL_INPUTS)
    args = parser.parse_args()
    output = args.output.resolve()
    manifest = prepare(args.history.resolve(), args.requests.resolve(), args.future.resolve(), output)
    print(json.dumps({'bundle': str(output), 'members': len(manifest['source_config']),
                      'tau_canopy_yr': manifest['tau_canopy_yr']}))


if __name__ == '__main__':
    main()
