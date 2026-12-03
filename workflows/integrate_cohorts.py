"""Integrate from matched member states with cohort-resolved diagnostics."""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np

import xarray as xr

ROOT = Path(__file__).resolve().parents[1]



def load_batch(plan, cell, selection, age_on=True, end=2099):
    from workflows import run_regional_forest_age_future as future
    from workflows.prepare_regional_forest_age_inputs import COHORT_RENEWAL_SCHEMA, load_runtime_inputs
    from workflows.run_regional_forest_age import drop_prescribed_co2
    history = ROOT / (cell["history_directory"] if "history_directory" in cell else plan["history_directory"])
    history_id = cell["history_run_identity"] if "history_run_identity" in cell else plan["history_run_identity"]
    report = json.loads((history / "report.json").read_text())
    if report["status"] != "passed_historical" or report["run_identity"] != history_id:
        raise ValueError(f"A different history is at the declared restart path: {history}")
    maintenance = None
    if future.REVISED:
        config = report["configuration"]
        maintenance = config.get("wood_maintenance_load")
        if (config.get("production_model") != COHORT_RENEWAL_SCHEMA or maintenance is None
                or report["input_manifest"]["sha256"] != future.fingerprint(future.INPUTS / "manifest.json")["sha256"]
                or ("wood_maintenance_load" in cell and cell["wood_maintenance_load"] != maintenance)):
            raise ValueError(f"The declared history uses different prepared inputs or maintenance: {history}")
    with xr.open_dataset(history / "final_state.nc") as ds:
        state = ds.isel(config=selection).load()
    with xr.open_dataset(history / "parameters.nc") as ds:
        parameters = ds.isel(config=selection).load()
    if any(ds.attrs.get("run_identity") != history_id for ds in (state, parameters)):
        raise ValueError(f"The restart products do not match the declared history: {history}")
    if future.REVISED and "rf_W_nat" not in state:
        raise ValueError(f"The restart lacks cohort natural live wood: {history}")
    with xr.open_dataset(ROOT / cell["forcing"]) as ds:
        forcing = ds.isel(config=selection, missing_dims="ignore").load()
    with xr.open_dataset(ROOT / cell["requests"]) as ds:
        requests = ds[["Q_sec_harvest", "Q_sec_harvest_by_label"]].isel(config=selection, missing_dims="ignore").load()
    if "Q_sec_harvest" not in forcing:
        forcing = xr.merge([forcing, requests], join="exact", compat="no_conflicts")
    forcing = future.slice_forcing(forcing, slice(None), end)
    future.check_restart_anchor(state, forcing, "emissions")
    forcing = drop_prescribed_co2(forcing)
    ids = plan["source_config"][selection]
    for value in (state, parameters, forcing):
        if value.source_config.values.tolist() != ids:
            raise RuntimeError("Original 500-member identity/order changed")
    if plan.get("histories", {}).get("comparison", {}).get("organ_production"):
        raise ValueError("Expected the globally shared natural-wood production response")
    _, layout, kernels, _ = load_runtime_inputs(future.INPUTS, births=tuple(state.birth_time.values),
        tau_years=future.TAU_YEARS, age_enabled=age_on, member_slice=selection,
        wood_maintenance_load=maintenance)
    layout.validate(state, 2022.)
    return state, parameters, forcing, layout, kernels

def integrate(state, parameters, forcing, layout, kernels, preference=None, *, keep_anchor=False):
    from workflows.main_age_process_support import DetailedAgeObserver
    from workflows.run_regional_forest_age import SUMMARIES
    from oscar._core._model._modules.regional_forest_age_diagnostics import AGE_EXCHANGES, HARVEST_EXCHANGES
    from oscar._core._model._modules.regional_forest_secondary_carbon import SEC_EXCHANGES, PROJECTION
    from oscar._core._model._modules.regional_forest_age_reference import (
        SELF_COUPLED_NPP_EXCHANGES, RENEWAL_EXCHANGES, assemble_native_forest_age_model,
    )
    model = assemble_native_forest_age_model(layout, age_production=kernels, age_clock=None,
        preference=preference, secondary_agb_events=("secmf_harv", "secyf_harv"), harvest_projection=PROJECTION)
    observer = DetailedAgeObserver(layout)
    retained = list(dict.fromkeys(list(SUMMARIES)+list(AGE_EXCHANGES)+list(HARVEST_EXCHANGES)+list(SEC_EXCHANGES)
        +["D_CO2", "D_CH4", "D_Tg", "D_Td", "D_Pg", "D_Tl", "r_Pl", "D_Ebb_CH4"]))
    retained += [name for name in SELF_COUPLED_NPP_EXCHANGES + RENEWAL_EXCHANGES
                 if name in model._land_step.exchanges and name not in retained]
    try:
        observer.install()
        annual, final = model(state, parameters, forcing, dtype=np.float64, var_keep=retained,
            keep_prog=False, get_final=True, nt=2, adapt_nt=False, scheme="imex")
        native, detailed = observer.datasets()
    finally:
        observer.restore()
    if not keep_anchor:
        annual = annual.sel(year=slice(2023, 2099))
    annual["D_Eff"] = forcing.D_Eff.sel(year=annual.year)
    annual["D_Fland_net"] = annual.D_Fland - annual.D_Eluc
    annual.D_Fland_net.attrs.update(units="PgC yr-1", definition="D_Fland minus D_Eluc; all native land pools, excluding permafrost")
    return annual, final, native, detailed
