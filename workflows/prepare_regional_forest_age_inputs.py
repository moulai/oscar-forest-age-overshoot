"""Load the regional cohort inputs, member identities and canopy timescales."""

import hashlib

import json

from pathlib import Path

import numpy as np

import xarray as xr

ROOT = Path(__file__).resolve().parents[1]

ENVIRONMENT = ('D_CO2', 'D_Tl', 'r_Pl')

MEMBER_HASH = 'ae263948f561c541cb3f6fcec5d8f2cc399b51c108b4613be61c626b598df81e'

COHORT_RENEWAL_SCHEMA = 'regional-forest-age-natural-wood-v2'

COHORT_RENEWAL_INPUTS = ROOT / 'data/processed/forest_age'

COHORT_RENEWAL_FUTURE_INPUTS = COHORT_RENEWAL_INPUTS / 'future'

WOOD_MAINTENANCE_SENSITIVITIES = {'m000': 0., 'm015': .15, 'm050': .50}

PI_END_YEAR = 850

PI_YEARS = 2000

PI_START_YEAR = PI_END_YEAR - PI_YEARS

def exact_coordinates(primary, other, dimensions=('config', 'reg_land')):
    """Reject reordering or relabeling instead of silently joining members."""
    for dim in dimensions:
        if dim in other.dims and not np.array_equal(primary[dim], other[dim]):
            raise ValueError('Coordinate mismatch: ' + dim)
    if 'config' in other.dims:
        if 'source_config' not in other.coords or not np.array_equal(primary.source_config, other.source_config):
            raise ValueError('Original member identity/order mismatch')

def cohort_renewal_manifest(directory):
    """Return the prepared input definition for the cohort-renewal model."""
    path = Path(directory) / 'manifest.json'
    if not path.is_file():
        return None
    with path.open() as stream:
        value = json.load(stream)
    return value if value.get('schema') == COHORT_RENEWAL_SCHEMA else None

def cohort_wood_maintenance(manifest, value=None):
    """Resolve the global load for this trajectory."""
    if manifest is None:
        if value is not None:
            raise ValueError('A wood maintenance load requires the prepared natural-wood inputs')
        return None
    load = float(manifest['wood_maintenance_load'] if value is None else value)
    if not np.isfinite(load) or load < 0.:
        raise ValueError('The wood maintenance load must be finite and nonnegative')
    return load

def cohort_births(end_year):
    return np.arange(PI_START_YEAR + 0.5, end_year, 1.0)

def layout_from_inputs(parameters, metadata, births, *, primary_harvest_selection='proportional', **options):
    """Construct model metadata without reading source rasters or changing IDs."""
    from oscar._core._model._modules.land_geometry import LandClass, EventSpec
    from oscar._core._model._modules.regional_forest_age import RegionalLayout
    classes = tuple(LandClass(str(name), str(b), str(role)) for name, b, role in
                    zip(metadata.luh_class.values, metadata.class_biome.values, metadata.class_role.values))
    events = tuple(
        EventSpec(
            str(name), str(metadata.event_source_class.values[i]),
            str(metadata.event_target_class.values[i]), str(metadata.event_kind.values[i]),
            str(metadata.event_vegetation_action.values[i]), str(metadata.event_age_action.values[i]),
            (primary_harvest_selection
             if str(metadata.event_kind.values[i]) == 'harvest'
             and str(metadata.event_source_class.values[i]) == 'primf'
             else 'proportional'),
            str(metadata.event_retained_split.values[i]),
        )
        for i, name in enumerate(metadata.event.values)
    )
    return RegionalLayout(tuple(parameters.reg_land.values), tuple(parameters.config.values), classes,
                          tuple(births), tuple(parameters.bio_land.values), tuple(parameters.box_hwp.values),
                          events, source_members=tuple(parameters.source_config.values), **options)

def load_runtime_inputs(directory, *, births, tau_years, age_enabled=True, weighting='capacity',
                        member_slice=None, wood_maintenance_load=None):
    """Load prepared inputs; no integration or implicit initial stock is supplied.

    The natural-wood input bundle carries one canopy timescale per region, calculated from all original members.
    The tau_years argument sets the timescale for the Chapman–Richards formulation.
    """
    from oscar._core._model._modules.regional_forest_age_reference import prepare_native_forest_parameters
    directory = Path(directory)
    revised = cohort_renewal_manifest(directory)
    maintenance = cohort_wood_maintenance(revised, wood_maintenance_load)
    with xr.open_dataset(directory / 'primary_parameters.nc') as original:
        if member_slice is not None and (
                not isinstance(member_slice, slice) or member_slice.step not in (None, 1)
                or member_slice.start is None or member_slice.stop is None
                or not 0 <= member_slice.start < member_slice.stop <= original.sizes['config']):
            raise ValueError('Computational members must be one bounded contiguous original slice')
        primary = original.isel(config=member_slice).load() if member_slice is not None else original.load()
    with xr.open_dataset(directory / 'calibration_environment.nc') as original:
        calibration = original.isel(config=member_slice).load() if member_slice is not None else original.load()
    parameters = prepare_native_forest_parameters(primary, calibration)
    metadata = xr.load_dataset(directory / 'land_metadata.nc')
    options = (
        {
            'age_primary': True,
            'renewal_fraction': revised['renewal_fraction'],
            'primary_harvest_selection': revised.get('primary_harvest_selection', 'oldest'),
        }
        if revised else {}
    )
    layout = layout_from_inputs(parameters, metadata, births, **options)
    kernels = None
    if age_enabled and revised:
        from oscar._core._model._modules.self_coupled_age_production import SelfCoupledAgeProduction
        tau = xr.load_dataarray(directory / 'canopy_timescales.nc')
        exact_coordinates(primary, tau, ('reg_land',))
        kernels = SelfCoupledAgeProduction(
            layout.regions, tau.values, k_can_pg_mha=revised['k_can_pg_mha'],
            wood_maintenance_load=maintenance)
    elif age_enabled:
        from oscar._core._model._modules.growth_curve import load_growth_curve
        from oscar._core._model._modules.land_carbon import AgeProduction
        curve = load_growth_curve(directory / 'growth_curve.nc', weighting=weighting)
        wood = xr.load_dataset(directory / 'wood_calibration.nc')
        if member_slice is not None:
            wood = wood.isel(config=member_slice)
        exact_coordinates(primary, wood)
        kernels = tuple(AgeProduction.from_calibration(curve, wood, r, tau_years=tau_years)
                        for r in layout.regions)
    return parameters, layout, kernels, metadata.Aland_initial

def fingerprint(path):
    path = Path(path)
    return {'path': str(path), 'size_bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
