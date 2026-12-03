"""Forest age production from canopy establishment and living wood density.

Production densities are PgC Mha-1 yr-1 and wood densities are PgC Mha-1.
The mature density comes from the independently advanced OSCAR reference.
"""
from dataclasses import dataclass

import numpy as np
import xarray as xr

from .dynamic_reference import ReferenceAdapter

DEFAULT_CANOPY_CARBON = 0.051845387
DEFAULT_WOOD_MAINTENANCE = 0.32


def _finite_scalar(value, name, *, strictly_positive):
    value = float(value)
    if not np.isfinite(value) or value < 0 or (strictly_positive and value == 0):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def compute_regional_canopy_timescales(
    parameters, calibration_environment, k_can_pg_mha=DEFAULT_CANOPY_CARBON
):
    """Derive fixed regional timescales from the complete prepared ensemble."""
    canopy_carbon = _finite_scalar(k_can_pg_mha, "canopy carbon", strictly_positive=True)
    adapter = ReferenceAdapter(parameters, calibration_environment, allocation_mode="fixed_calibration")
    coefficients = adapter.prepare(calibration_environment)
    mature_npp = coefficients.live_production[..., :2].sum(axis=-1).mean(axis=0)
    if not np.all(np.isfinite(mature_npp) & (mature_npp > 0)):
        raise ValueError("Calibration mean forest NPP must be positive and finite")
    return xr.DataArray(
        canopy_carbon / mature_npp,
        dims=("reg_land",),
        coords={"reg_land": list(adapter.region_ids)},
        name="tau_canopy_yr",
        attrs={"units": "yr"},
    )


@dataclass(frozen=True)
class ActiveAgeProduction:
    """Shared W/F multipliers on (region, class, birth) slots active in any member.

    The arrays have dimensions (config, active slot). For a slot absent from
    an individual member, the multiplier is one and the wood load is zero.
    """

    indices: tuple[np.ndarray, np.ndarray, np.ndarray]
    factors: np.ndarray
    wood_load: np.ndarray
    wood_load_clamped: np.ndarray
    nat_indices: tuple[np.ndarray, np.ndarray] | None = None
    nat_factors: np.ndarray | None = None


@dataclass(frozen=True)
class SelfCoupledAgeProduction:
    """Fixed canopy timescales and maintenance settings for all cohort slots.

    A birth cutoff can specify a different response for births after the cutoff.
    The selected rule follows the cohort across simulation years.
    """

    region_ids: tuple
    tau_canopy_yr: np.ndarray
    k_can_pg_mha: float = DEFAULT_CANOPY_CARBON
    wood_maintenance_load: float = DEFAULT_WOOD_MAINTENANCE
    birth_cutoff: float | None = None
    existing_enabled: bool = True
    future_enabled: bool = True
    future_wood_maintenance_load: float | None = None

    def __post_init__(self):
        regions = tuple(self.region_ids)
        if not regions or len(regions) != len(set(regions)):
            raise ValueError("Canopy timescales require unique region identities")
        if isinstance(self.tau_canopy_yr, xr.DataArray) and (
            self.tau_canopy_yr.dims != ("reg_land",)
            or tuple(self.tau_canopy_yr.reg_land.values) != regions
        ):
            raise ValueError("Canopy timescale coordinates differ from the declared regions")
        timescales = np.array(self.tau_canopy_yr, dtype=float, copy=True)
        if timescales.shape != (len(regions),) or not np.all(np.isfinite(timescales) & (timescales > 0)):
            raise ValueError("Each region requires a positive, finite canopy timescale")
        timescales.setflags(write=False)
        object.__setattr__(self, "region_ids", regions)
        object.__setattr__(self, "tau_canopy_yr", timescales)
        for name, strictly_positive in (("k_can_pg_mha", True), ("wood_maintenance_load", False)):
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name, strictly_positive=strictly_positive))
        if self.future_wood_maintenance_load is not None:
            object.__setattr__(self, "future_wood_maintenance_load", _finite_scalar(
                self.future_wood_maintenance_load, "future wood maintenance load", strictly_positive=False))
        if self.birth_cutoff is None:
            if not self.existing_enabled or not self.future_enabled or self.future_wood_maintenance_load is not None:
                raise ValueError("Birth-specific production settings require a cohort birth cutoff")
        elif not np.isfinite(self.birth_cutoff):
            raise ValueError("Cohort birth cutoff must be finite")

    def prepare(self, layout, state, rates, t0, t1, w_mat_mid, *, cohort_ages=None):
        """Predict wood density at the midpoint, then correct its NPP multiplier."""
        if self.region_ids != layout.regions:
            raise ValueError("Canopy timescale and native layout region identities differ")
        density = np.asarray(w_mat_mid)
        if density.shape != (len(layout.members), len(layout.regions)):
            raise ValueError("Expected mature reference wood density for each member and region")

        forest_area = state.rf_A_forest.values
        ri, fi, ki = np.nonzero(np.any(forest_area > 0, axis=0))
        area = forest_area[:, ri, fi, ki]
        present = area > 0
        reference = density[:, ri]
        if np.any(present & (~np.isfinite(reference) | (reference <= 0))):
            raise ValueError("Active cohorts require positive, finite mature reference wood density")

        ri_n, ki_n = np.nonzero(np.any(forest_area > 0, axis=(0, 2)))
        if ri_n.size == 0:
            empty_m = np.empty((len(layout.members), 0), dtype=float)
            empty_b = np.empty((len(layout.members), 0), dtype=bool)
            return ActiveAgeProduction((ri, fi, ki), empty_m, empty_m, empty_b,
                                       nat_indices=(ri_n, ki_n), nat_factors=empty_m)

        births = np.asarray(layout.births)
        if cohort_ages is None:
            ages_n = np.maximum(0.5 * (t0 + t1) - births[ki_n], 0.)
        else:
            ages_n = np.asarray(cohort_ages)[ki_n]
        canopy_n = -np.expm1(-ages_n / self.tau_canopy_yr[ri_n])
        maintenance_n = self.wood_maintenance_load
        enabled_n = True
        if self.birth_cutoff is not None:
            future_n = births[ki_n] > self.birth_cutoff
            enabled_n = np.where(future_n, self.future_enabled, self.existing_enabled)
            if self.future_wood_maintenance_load is not None:
                maintenance_n = np.where(future_n, self.future_wood_maintenance_load, maintenance_n)
        canopy_input_n = (1. + maintenance_n) * canopy_n

        # Evaluate wood saturation along the undisturbed natural cohort wood density trajectory
        # u_nat(a) = w_nat(a) / w_mat so partial keep-age harvest does not inflate production.
        w0_nat = state.rf_W_nat.values[:, ri_n, ki_n]
        reference_n = density[:, ri_n]
        safe_ref_n = np.where(np.isfinite(reference_n) & (reference_n > 0), reference_n, 1.)
        u0_nat = np.clip(w0_nat / safe_ref_n, 0., 1.)
        g0_nat = np.where(enabled_n, np.maximum(0., canopy_input_n - maintenance_n * u0_nat), 1.)

        # The predictor is a constant-source stock update over half the step.
        # Its loss and source integrals can be computed once for each region.
        half_dt = 0.5 * (t1 - t0)
        z = half_dt * (rates.mortality[..., 0] + rates.fire[..., 0])
        phi1 = np.divide(-np.expm1(-z), z, out=np.ones_like(z), where=z != 0.)
        source_integral = rates.production[..., 0] * half_dt * phi1
        w_mid_nat = w0_nat * np.exp(-z[:, ri_n]) + source_integral[:, ri_n] * g0_nat

        rel_nat = w_mid_nat / safe_ref_n
        clamped_n = rel_nat > 1.
        u_mid_nat = np.clip(rel_nat, 0., 1., out=rel_nat)
        g_mid_nat = np.where(enabled_n, np.maximum(0., canopy_input_n - maintenance_n * u_mid_nat), 1.)

        slot_map = np.full((len(layout.regions), len(births)), -1, dtype=np.intp)
        slot_map[ri_n, ki_n] = np.arange(ri_n.size, dtype=np.intp)
        matched = slot_map[ri, ki]

        factors = np.where(present, g_mid_nat[:, matched], 1.)
        wood_load = np.where(present, u_mid_nat[:, matched], 0.)
        clamped = np.where(present, clamped_n[:, matched], False)
        return ActiveAgeProduction((ri, fi, ki), factors, wood_load, clamped,
                                   nat_indices=(ri_n, ki_n), nat_factors=g_mid_nat)
