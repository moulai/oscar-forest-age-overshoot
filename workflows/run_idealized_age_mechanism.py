#!/usr/bin/env python3
"""Local 1-ha age-mechanism experiments using the formal carbon kernel.

These fixed-environment experiments use the same forest processes as the
global runs and start each treatment from the same H1 pasture donor.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workflows.prepare_regional_forest_age_inputs import (
    COHORT_RENEWAL_INPUTS, COHORT_RENEWAL_SCHEMA, WOOD_MAINTENANCE_SENSITIVITIES,
    cohort_renewal_manifest, cohort_wood_maintenance, load_runtime_inputs,
)
from oscar._core._model._modules.regional_forest_age import (
    STATE_NAMES, RegionalRates, advance_carbon, apply_annual_events,
)
from oscar._core._model._modules.regional_forest_age_reference import (
    fast_native_coefficients, cached_hwp_loss,
)
from oscar._core._model._modules.dynamic_reference import ReferenceState, advance_reference
from oscar._core._model._modules.dead_carbon import DeadCarbonRates

INPUTS = COHORT_RENEWAL_INPUTS
HISTORY = ROOT / "outputs/age_module/historical_emissions/H1"
SOURCE_SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
HISTORY_DONOR_FIELDS = ("rf_A_nonforest", "rf_C_nonforest", "rf_C_cwd", "rf_C_soil", "rf_C_hwp",
                        "rf_ref_live", "rf_ref_cwd", "rf_ref_soil")
AREA_MHA = 1.e-6
T0 = 2022.5
CONFIGURATIONS = (
    ("L1", "pulse", True, None), ("L2", "pulse", False, None),
    ("L3", "distributed", True, None), ("L4", "distributed", False, None),
    *((f"L1_{label}", "pulse", True, load) for label, load in WOOD_MAINTENANCE_SENSITIVITIES.items()),
)
PGC_TO_MGC = 1.e9
FLUX_NAMES = ("production", "net_uptake", "fire", "crop_harvest", "grazing",
              "cwd_respiration", "soil_respiration", "hwp_respiration")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def carbon_by_region(state):
    return (state.rf_W_primary.values + state.rf_F_primary.values
            + state.rf_W_forest.values.sum(axis=(2, 3))
            + state.rf_F_forest.values.sum(axis=(2, 3))
            + state.rf_C_nonforest.values.sum(axis=2)
            + state.rf_C_cwd.values.sum(axis=2)
            + state.rf_C_soil.values.sum(axis=2)
            + state.rf_C_hwp.values.sum(axis=(2, 3)))


def read_history_donor(directory, member_slice):
    with xr.open_dataset(directory / "parameters.nc") as source:
        parameters = source.isel(config=member_slice).load()
    with xr.open_dataset(directory / "final_state.nc") as raw:
        state = raw[list(HISTORY_DONOR_FIELDS)].isel(config=member_slice).load()
    return parameters, state


def history_donor(start, stop, *, history_parts=None):
    """Read the native donor slice or rebuild one 20-member slice from completed histories."""
    if history_parts is None:
        from workflows.run_regional_forest_age_future import history_report
        report = history_report("H1", "emissions")
        donors = read_history_donor(HISTORY, slice(start, stop))
        if any(ds.attrs.get("run_identity") != report["run_identity"] for ds in donors) or int(donors[1].year) != 2022:
            raise ValueError("The pasture donor products do not match their published H1 2022 history")
        return donors

    from workflows.run_regional_forest_age_batches import merge_member_datasets

    parts = tuple(Path(part).resolve(strict=True) for part in history_parts)
    if len(parts) != 4 or not (0 <= start < stop <= 500 and start % 20 == 0 and stop - start == 20):
        raise ValueError("Early local donors require one original 20-member group of four history batches")
    history = parts[0].parents[1]
    expected_parts = tuple(history / "batches" / f"{first:03d}_{first + 5:03d}" for first in range(start, stop, 5))
    if history.name != "H1" or history.parent.name != "historical_emissions" or parts != expected_parts:
        raise ValueError("Early local donors must use consecutive original emissions H1 batch directories")
    parent = json.loads((history / "status.json").read_text())
    manifest_bytes = (INPUTS / "manifest.json").read_bytes()
    input_id = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    ids = manifest["source_config"]
    config = parent["configuration"]
    if (parent.get("members") != 500 or parent.get("source_config") != ids
            or parent["input_manifest"]["sha256"] != input_id or not parent.get("run_identity")
            or config.get("phase") != "history" or config.get("age_production") != "on"
            or config.get("production_model") != COHORT_RENEWAL_SCHEMA
            or config.get("wood_maintenance_load") != manifest["wood_maintenance_load"]
            or config.get("emissions_driven") is not True):
        raise ValueError("History is not the formal 500-member emissions H1 parent")

    donors = []
    for first, directory in zip(range(start, stop, 5), parts):
        report, published = (json.loads((directory / name).read_text()) for name in ("report.json", "status.json"))
        child = report["configuration"]
        identity = report.get("run_identity")
        if (report != published or report.get("status") != "passed_historical_batch" or not identity
                or report.get("code_commit") != parent.get("code_commit") or report.get("members") != 5
                or report["input_manifest"]["sha256"] != input_id
                or report["spinup_identity"] != parent["spinup_identity"]
                or report.get("secondary_extension") != parent.get("secondary_extension")
                or report.get("source_config") != ids[first:first + 5]
                or (child.get("member_start"), child.get("member_stop")) != (first, first + 5)
                or [phase["end"] for phase in report["phases"]] != [860, 1750, 2010, 2020, 2022]
                or any(child.get(key) != config.get(key) for key in (
                    "phase", "emissions_driven", "age_production", "production_model", "history_policy",
                    "harvest_contract", "tau_years", "nt", "wood_maintenance_load"))):
            raise ValueError(f"History batch is incomplete or differs from the emissions H1 parent: {directory}")
        parameters, state = read_history_donor(directory, slice(None))
        if (any(dataset.attrs.get("run_identity") != identity for dataset in (parameters, state))
                or "year" not in state.coords or state.year.ndim != 0 or int(state.year) != 2022):
            raise ValueError(f"History batch products do not belong to its reported 2022 restart: {directory}")
        donors.append((parameters, state))

    expected = xr.Dataset(coords={"config": np.arange(start, stop), "source_config": ("config", ids[start:stop])})
    return tuple(merge_member_datasets(list(datasets), expected, parent["run_identity"])
                 for datasets in zip(*donors))


def donor_fingerprints(donors):
    """Hash data and coordinates with their original dimensions, dtype and bits."""
    fingerprints = {}
    for label, dataset in zip(("parameters", "state"), donors):
        digest = hashlib.sha256()
        for name, variable in sorted(dataset.variables.items()):
            value = np.asarray(variable.values)
            digest.update(json.dumps((name, variable.dims, value.shape, value.dtype.str)).encode())
            if value.dtype.kind == "O":
                digest.update(json.dumps(value.tolist(), ensure_ascii=False).encode())
            else:
                digest.update(value.tobytes(order="C"))
        fingerprints[label] = digest.hexdigest()
    return fingerprints


def history_donor_fingerprints(start, stop, *, history_parts=None):
    """Compare early donor receipts against the same slice of the merged H1 donor."""
    return donor_fingerprints(history_donor(start, stop, history_parts=history_parts))


def prepare_batch(start, stop, years, *, donor=None):
    member_slice = slice(start, stop)
    _, layout, kernels, _ = load_runtime_inputs(
        INPUTS, births=T0 + np.arange(years + 1), tau_years=2,
        age_enabled=True, member_slice=member_slice)
    event = next(e for e in layout.events if e.event_id == "pastr_to_secdf")
    if (event.kind, event.vegetation_action, event.age_action, event.retained_split) != (
            "conversion", "retain", "reset", "source_p_wood"):
        raise ValueError("The formal pasture-establishment event semantics changed")
    layout = replace(layout, events=(event,))
    parameters, source = history_donor(start, stop) if donor is None else donor
    with xr.open_dataset(INPUTS / "calibration_environment.nc") as frozen_environment:
        environment = frozen_environment.isel(config=member_slice).load()
    if not np.array_equal(parameters.source_config.values, layout.parameter_ids):
        raise ValueError("Historical and runtime original member identities differ")
    if not np.array_equal(source.source_config.values, parameters.source_config.values):
        raise ValueError("Common state member order differs")
    pasture_classes = [c.class_id for c in layout.classes if c.biome == "Pasture"]
    if pasture_classes != ["pastr"]:
        raise ValueError("This local experiment requires the documented pasture support")
    source_area = source.rf_A_nonforest.sel(nonforest_class="pastr").values
    eligibility = np.isfinite(source_area) & (source_area >= AREA_MHA)
    if not eligibility.all():
        bad = np.argwhere(~eligibility)
        raise ValueError("Unavailable 1-ha pasture donors, no substitution: " + repr(bad.tolist()))
    scale = AREA_MHA / source_area
    state = layout.empty_state(T0)
    pi = list(layout.biomes).index("Pasture")
    ni = list(layout.nonforest_classes).index("pastr")
    state.rf_A_nonforest.values[:, :, ni] = AREA_MHA
    state.rf_C_nonforest.values[:, :, ni] = source.rf_C_nonforest.sel(nonforest_class="pastr").values * scale
    for name in ("rf_C_cwd", "rf_C_soil"):
        state[name].values[:, :, pi] = source[name].sel(bio_land="Pasture").values * scale
    state.rf_C_hwp.values[:, :, pi, :] = source.rf_C_hwp.sel(bio_land="Pasture").values * scale[:, :, None]
    reference = ReferenceState(tuple(layout.parameter_ids), layout.regions, T0,
                               source.rf_ref_live.values.copy(), source.rf_ref_cwd.values.copy(),
                               source.rf_ref_soil.values.copy())
    layout.validate(state, T0)
    return parameters, environment, layout, kernels, state, reference, source_area


def make_event(state, layout, parameters, amount, relative_year):
    """Use the normal discrete event and its actual live/dead carbon routing."""
    demand = np.full((len(layout.regions), 1), amount, dtype=float)
    weights = np.ones((len(layout.regions), 1, len(layout.slots)))
    pwood = parameters.rf_p_wood.values
    phwp = parameters.rf_p_hwp.values
    pieces = []
    largest_residual = 0.
    for mi, member in enumerate(layout.members):
        single_layout = replace(layout, members=(member,), source_members=(layout.parameter_ids[mi],))
        single, ledger = apply_annual_events(
            state.isel(config=slice(mi, mi + 1)), single_layout, T0 + relative_year,
            demand, weights, pwood[mi:mi + 1], phwp[mi:mi + 1])
        largest_residual = max(largest_residual, float(abs(ledger.budget_residual).max()))
        pieces.append(single)
    return xr.concat(pieces, dim="config", data_vars="minimal", coords="minimal",
                     compat="equals", join="exact"), largest_residual


def frozen_environment_rates(parameters, environment, layout, reference, years):
    coefficients = fast_native_coefficients(environment, parameters, layout)
    product_loss = cached_hwp_loss(parameters, layout.empty_state(T0))
    prepared = []
    for _ in range(years * 2):
        step = advance_reference(reference, coefficients, .5)
        dead = tuple(DeadCarbonRates(layout.members, layout.biomes, layout.products,
                    step.cwd_rate[:, ri], step.soil_rate[:, ri],
                    coefficients.cwd_resp_fraction[:, ri], product_loss[:, ri])
                     for ri in range(len(layout.regions)))
        rates = RegionalRates(coefficients.live_production, coefficients.live_mortality,
                              coefficients.live_fire, coefficients.live_crop, coefficients.live_graz,
                              coefficients.live_cwd_fraction, dead)
        prepared.append((rates, .5 * (reference.live[..., 0] + step.state.live[..., 0])))
        reference = step.state
    return prepared, product_loss


def stock_fields(state, legacy_initial, product_loss, elapsed):
    legacy = legacy_initial * np.exp(-product_loss * elapsed)
    return {
        "forest_live_W": state.rf_W_forest.values.sum(axis=(2, 3)),
        "forest_live_F": state.rf_F_forest.values.sum(axis=(2, 3)),
        "nonforest_live": state.rf_C_nonforest.values.sum(axis=2),
        "cwd": state.rf_C_cwd.values.sum(axis=2),
        "soil": state.rf_C_soil.values.sum(axis=2),
        "hwp": state.rf_C_hwp.values.sum(axis=(2, 3)),
        "hwp_shared_legacy": legacy.sum(axis=(2, 3)),
        "hwp_new_event": (state.rf_C_hwp.values - legacy).sum(axis=(2, 3)),
        "total_carbon": carbon_by_region(state),
    }


def simulate_batch(task, *, history_parts=None):
    start, stop, years, output = task
    tick = time.time()
    donor = history_donor(start, stop, history_parts=history_parts) if history_parts is not None else None
    fingerprints = donor_fingerprints(donor) if donor is not None else None
    parameters, environment, layout, production, initial, reference, donor_area = prepare_batch(
        start, stop, years, donor=donor)
    rates, product_loss = frozen_environment_rates(parameters, environment, layout, reference, years)
    birth_times = np.asarray(layout.births)
    endpoints = []
    fluxes = []
    initial_total = carbon_by_region(initial)
    legacy_initial = initial.rf_C_hwp.values.copy()
    max_event_residual = 0.
    max_cumulative_residual = 0.
    for label, schedule, age_on, maintenance in CONFIGURATIONS:
        kernel = production if maintenance is None else replace(production, wood_maintenance_load=maintenance)
        state = initial.copy(deep=True)
        cumulative = np.zeros_like(initial_total)
        cumulative_forest_area = np.zeros_like(initial_total)
        end_data = {name: [] for name in stock_fields(state, legacy_initial, product_loss, 0)}
        end_data.update({"forest_area": [], "nonforest_area": [], "forest_area_years": [], "mean_forest_age": []})
        flow_data = {name: [] for name in FLUX_NAMES}
        flow_data.update({"forest_production": [], "nonforest_production": [], "direct_age_production": [],
                          "cumulative_net_uptake": [], "cumulative_production": []})
        cumulative_production = np.zeros_like(initial_total)
        for year in range(years + 1):
            if (schedule == "pulse" and year == 0) or (schedule == "distributed" and year < 20):
                amount = AREA_MHA if schedule == "pulse" else AREA_MHA / 20
                state, residual = make_event(state, layout, parameters, amount, year)
                max_event_residual = max(max_event_residual, residual)
            for name, value in stock_fields(state, legacy_initial, product_loss, year).items():
                end_data[name].append(value)
            area = state.rf_A_forest.values.sum(axis=(2, 3))
            end_data["forest_area"].append(area / AREA_MHA)
            end_data["nonforest_area"].append(state.rf_A_nonforest.values.sum(axis=2) / AREA_MHA)
            end_data["forest_area_years"].append(cumulative_forest_area.copy())
            ages = np.maximum(T0 + year - birth_times, 0.)
            age_area = (state.rf_A_forest.values * ages).sum(axis=(2, 3))
            end_data["mean_forest_age"].append(np.divide(age_area, area, out=np.full_like(area, np.nan), where=area > 0))
            if year == years:
                break
            annual = {name: np.zeros_like(initial_total) for name in flow_data}
            for half in range(2):
                si = year * 2 + half
                t = T0 + year + half * .5
                step_rates, reference_wood = rates[si]
                factors = kernel.prepare(layout, state, step_rates, t, t + .5, reference_wood) if age_on else None
                if age_on:
                    region, land_class, birth = factors.indices
                    affected = state.rf_A_forest.values[:, region, land_class, birth]
                    delta = step_rates.production[:, region, :2].sum(axis=-1) * affected * (factors.factors - 1.)
                    np.add.at(annual["direct_age_production"], (slice(None), region), delta * .5)
                cumulative_forest_area += state.rf_A_forest.values.sum(axis=(2, 3)) / AREA_MHA * .5
                state, ledger = advance_carbon(state, layout, t, t + .5, step_rates, factors)
                for name in FLUX_NAMES:
                    annual[name] += ledger[name].values.sum(axis=2)
                annual["forest_production"] += (ledger.forest_wood_production.values + ledger.forest_other_production.values)
            annual["nonforest_production"] = annual["production"] - annual["forest_production"]
            cumulative += annual["net_uptake"]
            cumulative_production += annual["production"]
            annual["cumulative_net_uptake"] = cumulative.copy()
            annual["cumulative_production"] = cumulative_production.copy()
            residual = carbon_by_region(state) - initial_total - cumulative
            max_cumulative_residual = max(max_cumulative_residual, float(np.max(np.abs(residual))))
            for name, value in annual.items():
                flow_data[name].append(value)
        coords = {"relative_year": np.arange(years + 1), "config": list(layout.members),
                  "reg_land": list(layout.regions), "source_config": ("config", list(layout.parameter_ids))}
        e = xr.Dataset({name: (("relative_year", "config", "reg_land"), np.stack(value))
                        for name, value in end_data.items()}, coords=coords)
        for name in e:
            if name in ("forest_area", "nonforest_area"):
                e[name].attrs["units"] = "ha per initial ha"
            elif name == "forest_area_years":
                e[name].attrs["units"] = "ha yr per initial ha"
            elif name == "mean_forest_age":
                e[name].attrs["units"] = "yr"
            else:
                e[name] *= PGC_TO_MGC
                e[name].attrs["units"] = "MgC per initial ha"
        f = xr.Dataset({name: (("relative_year", "config", "reg_land"), np.stack(value))
                        for name, value in flow_data.items()}, coords={**coords, "relative_year": np.arange(1, years + 1)})
        for name in f:
            f[name] *= PGC_TO_MGC
            f[name].attrs["units"] = "MgC per initial ha" if name.startswith("cumulative") else "MgC per initial ha yr-1"
        endpoints.append(e.expand_dims(experiment=[label]))
        fluxes.append(f.expand_dims(experiment=[label]))
    endpoints = xr.concat(endpoints, dim="experiment", data_vars="all", coords="minimal", compat="override")
    fluxes = xr.concat(fluxes, dim="experiment", data_vars="all", coords="minimal", compat="override")
    for dataset in (endpoints, fluxes):
        dataset.coords["schedule"] = ("experiment", [v[1] for v in CONFIGURATIONS])
        dataset.coords["age_production"] = ("experiment", ["on" if v[2] else "off" for v in CONFIGURATIONS])
        dataset.coords["wood_maintenance_load"] = ("experiment", [
            production.wood_maintenance_load if v[3] is None else v[3] for v in CONFIGURATIONS])
        dataset["wood_maintenance_load"].attrs["units"] = "1"
    endpoints["initial_pasture_source_area_Mha"] = (("config", "reg_land"), donor_area)
    batchdir = Path(output) / "batches"
    encoding = lambda dataset: {n: {"zlib": True, "complevel": 2} for n in dataset.data_vars}
    endpoints.to_netcdf(batchdir / f"endpoints_{start:03d}_{stop:03d}.nc", engine="h5netcdf", encoding=encoding(endpoints))
    fluxes.to_netcdf(batchdir / f"fluxes_{start:03d}_{stop:03d}.nc", engine="h5netcdf", encoding=encoding(fluxes))
    receipt = {"status": "complete", "member_start": start, "member_stop": stop,
               "source_config": list(map(int, layout.parameter_ids)), "regions": list(layout.regions),
               "years": years, "runtime_seconds": time.time() - tick,
               "max_event_carbon_residual_PgC": max_event_residual,
               "max_cumulative_carbon_residual_PgC": max_cumulative_residual,
               "donor_area_available": True}
    if fingerprints is not None:
        receipt.update(input_fingerprints=fingerprints, source_script_sha256=SOURCE_SCRIPT_SHA256)
    write_json(batchdir / f"receipt_{start:03d}_{stop:03d}.json", receipt)
    return receipt


def verified_batch(task, source_config):
    """Reuse a private early result only after checking the published H1 donor."""
    start, stop, years, output = task
    batchdir = Path(output) / "batches"
    label = f"{start:03d}_{stop:03d}"
    try:
        receipt = json.loads((batchdir / f"receipt_{label}.json").read_text())
    except (OSError, ValueError):
        return None
    expected = {"status": "complete", "member_start": start, "member_stop": stop, "years": years,
                "source_config": source_config[start:stop], "donor_area_available": True,
                "source_script_sha256": SOURCE_SCRIPT_SHA256}
    if (not isinstance(receipt, dict) or any(receipt.get(key) != value for key, value in expected.items())
        or not receipt.get("input_fingerprints")):
        return None
    residuals = [receipt.get(key) for key in ("max_event_carbon_residual_PgC", "max_cumulative_carbon_residual_PgC")]
    if any(not isinstance(value, (int, float)) or not np.isfinite(value) for value in residuals):
        return None
    donors = history_donor(start, stop)
    if (receipt["input_fingerprints"] != donor_fingerprints(donors)
            or receipt.get("regions") != donors[1].reg_land.values.tolist()):
        return None
    default_load = cohort_wood_maintenance(cohort_renewal_manifest(INPUTS))
    common = {
        "experiment": [label for label, _, _, _ in CONFIGURATIONS],
        "schedule": [schedule for _, schedule, _, _ in CONFIGURATIONS],
        "age_production": ["on" if age_on else "off" for _, _, age_on, _ in CONFIGURATIONS],
        "wood_maintenance_load": [default_load if load is None else load for _, _, _, load in CONFIGURATIONS],
        "config": np.arange(start, stop), "source_config": expected["source_config"], "reg_land": receipt["regions"],
    }
    products = (
        ("endpoints", 0, ("forest_area", "mean_forest_age", "initial_pasture_source_area_Mha")),
        ("fluxes", 1, ("production", "net_uptake")),
    )
    try:
        for stem, first_year, fields in products:
            with xr.open_dataset(batchdir / f"{stem}_{label}.nc") as data:
                axes = {**common, "relative_year": np.arange(first_year, years + 1)}
                if (any(name not in data.coords or not np.array_equal(data[name].values, values)
                        for name, values in axes.items()) or any(name not in data for name in fields)):
                    return None
    except (OSError, ValueError, KeyError):
        return None
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/age_module/stand_experiments")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--interface-check", action="store_true", help="Only first original 10 members and one year")
    parser.add_argument("--reuse-verified-batches", action="store_true",
                        help="Reuse early local batches that match the published H1 donor")
    args = parser.parse_args()
    if args.interface_check and args.reuse_verified_batches:
        parser.error("--reuse-verified-batches requires the formal local experiment")
    members, years = (10, 1) if args.interface_check else (500, 100)
    from workflows.run_regional_forest_age_future import history_report
    history = history_report("H1", "emissions")
    if history.get("members") != 500 or history["configuration"].get("production_model") != COHORT_RENEWAL_SCHEMA:
        raise ValueError("The full H1 emissions history is required for the pasture donor")
    default_load = history["configuration"]["wood_maintenance_load"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "batches").mkdir(exist_ok=True)
    plan = {"status": "running", "kind": "interface_check" if args.interface_check else "formal_local_experiment",
            "schema": "natural-wood-v2-local-mechanism",
            "configuration_count": len(CONFIGURATIONS), "regional_columns": 11, "parameter_members": members,
            "configurations": [dict(experiment=label, schedule=schedule, age_production="on" if age_on else "off",
                                    wood_maintenance_load=default_load if load is None else load)
                               for label, schedule, age_on, load in CONFIGURATIONS],
            "original_member_policy": "Unchanged IDs, order and joint parameters; no sampling or weighting",
            "climate_worlds": False, "relative_years": [0, years], "native_dt_years": .5,
            "area_ha": 1., "birth_times": (T0 + np.arange(years + 1)).tolist(),
            "environment": str(INPUTS / "calibration_environment.nc"),
            "environment_support": "Fixed formal arithmetic 2000-2019 calibration environment, member and region specific",
            "common_state": str(HISTORY / "final_state.nc"), "parameters": str(HISTORY / "parameters.nc"),
            "history_run_identity": history["run_identity"],
            "source_event": "pastr_to_secdf: retain live biomass; reset birth; split by formal source p_wood",
            "initialization": "1 ha of common H1-2022 pasture; live/dead/product stocks scaled by actual Pasture area",
            "hwp_scope": "Shared biome-product legacy normalized by area, not ancestry of one physical hectare",
            "reference_scope": "Native density reference evolves under fixed E; soil input response remains active",
            "pulse": "1 ha at relative t0", "distributed": "1/20 ha at relative t0 through 19",
            "time_support": "Endpoint stocks after that integer-year event; flux label y integrates (y-1,y). Event has no instant atmospheric loss.",
            "interpretation": "Idealized fixed-environment response with state-dependent forest production and same-class renewal",
            "source_script_sha256": SOURCE_SCRIPT_SHA256}
    write_json(args.output / "manifest.json", plan)
    shutil.copy2(__file__, args.output / "source_used.py")
    tasks = [(a, min(a + args.batch, members), years, str(args.output)) for a in range(0, members, args.batch)]
    tick = time.time()
    receipts, pending = [], []
    for task in tasks:
        reused = verified_batch(task, history["source_config"]) if args.reuse_verified_batches else None
        if reused is None:
            pending.append(task)
        else:
            receipts.append(reused)
    if args.reuse_verified_batches:
        plan["reused_early_batches"] = len(receipts)
        print(json.dumps({"reused_early_batches": len(receipts), "pending_batches": len(pending)}), flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(pending))) as pool:
            for future in as_completed([pool.submit(simulate_batch, task) for task in pending]):
                receipt = future.result()
                receipts.append(receipt)
                print(json.dumps({"completed_original_members": sum(r["member_stop"] - r["member_start"] for r in receipts),
                                  "target": members, "batch": [receipt["member_start"], receipt["member_stop"]],
                                  "batch_seconds": round(receipt["runtime_seconds"], 1)}), flush=True)
    for stem in ("endpoints", "fluxes"):
        datasets = [xr.load_dataset(args.output / "batches" / f"{stem}_{a:03d}_{b:03d}.nc") for a, b, _, _ in tasks]
        combined = xr.concat(datasets, dim="config", data_vars="minimal", coords="minimal", compat="equals", join="exact")
        if not np.array_equal(combined.config.values, np.arange(members)):
            raise ValueError("Computational concatenation changed original member order")
        combined.attrs.update({k: str(v) for k, v in plan.items() if k not in ("status",)})
        combined.to_netcdf(args.output / f"{stem}_all500.nc", engine="h5netcdf",
                           encoding={n: {"zlib": True, "complevel": 3} for n in combined.data_vars})
    plan.update(status="complete", elapsed_seconds=time.time() - tick,
                complete_members=members, complete_regional_parameter_columns=11 * members,
                complete_configuration_columns=len(CONFIGURATIONS) * 11 * members,
                max_event_carbon_residual_PgC=max(r["max_event_carbon_residual_PgC"] for r in receipts),
                max_cumulative_carbon_residual_PgC=max(r["max_cumulative_carbon_residual_PgC"] for r in receipts))
    write_json(args.output / "manifest.json", plan)
    # Combined formal products retain all original rows; computational shards
    # have no separate scientific identity and are removed after collection.
    shutil.rmtree(args.output / "batches")
    print(json.dumps({"status": "complete", "output": str(args.output), "seconds": round(time.time() - tick, 1)}), flush=True)


if __name__ == "__main__":
    main()
