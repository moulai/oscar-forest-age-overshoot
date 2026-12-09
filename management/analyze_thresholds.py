#!/usr/bin/env python3
"""Validate and summarize the four matched Cancel and Shift age cutoffs."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr

FORMAL = Path("outputs/age_module")
OUT = FORMAL / "management_thresholds"
METADATA = Path("data/processed/forest_age/land_metadata.nc")
SCENARIOS = ("VL", "LN")
CUTOFFS = (10, 20, 30, 40)
YEARS = np.arange(2023, 2100)
WINDOW = np.arange(2022, 2100)
C_POS = np.arange(500)
AGES = {"0_to_5": 0, "5_to_10": 5, "10_to_20": 10, "20_to_30": 20, "30_to_40": 30,
        "40_to_60": 40, "60_to_100": 60, "100_plus": 100}
KEYS = ["scenario", "policy", "production", "cutoff_years"]
TOL = 1e-9
ANALYSIS_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def identity(content):
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def check_plan(path):
    p = read(path)
    require(identity({k: v for k, v in p.items() if k not in ("plan_identity", "prepared_at_utc")})
            == p["plan_identity"], f"Bad plan identity: {path}")
    return p


def check_ids(ds, ids, years=None):
    np.testing.assert_array_equal(ds.config.values, C_POS)
    np.testing.assert_array_equal(ds.source_config.values, ids)
    if years is not None:
        np.testing.assert_array_equal(ds.year.values, years)


def summed(value, keep=("config",)):
    dims = [dim for dim in value.dims if dim not in keep]
    return value.sum(dims, skipna=False).transpose(*keep).load()


def align_t(annual, hist):
    historical = hist.D_Tg.sel(year=np.arange(2013, 2023)).transpose("config", "year").values
    offset = 1.15 - historical.mean(axis=1)
    raw = np.column_stack((historical[:, -1], annual.D_Tg.transpose("config", "year").values))
    aligned = raw + offset[:, None]
    np.testing.assert_allclose((historical + offset[:, None]).mean(axis=1), 1.15, rtol=0, atol=1e-14)
    return raw, aligned, offset


def event_lists():
    with xr.open_dataset(METADATA) as ds:
        forest = set(ds.luh_class.where(ds.class_role != "nonforest", drop=True).values.tolist())
        source = ds.event_source_class
        target = ds.event_target_class
        clear = (source == "secdf") & (ds.event_kind == "conversion") & (ds.event_vegetation_action == "clear")
        clear_to_nonforest = clear & ~target.isin(list(forest))
        nonforest = ~source.isin(list(forest))
        planting = nonforest & target.isin(list(forest)) & (ds.event_kind == "conversion")
        return (ds.event.where(m, drop=True).values.tolist() for m in (clear, clear_to_nonforest, nonforest, planting))


def close(a, b, message):
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL, err_msg=message)


def inputs_for(scenario, source):
    cell = next(c for c in source["cells"] if c["scenario"] == scenario)
    with xr.open_dataset(cell["forcing"]) as ds:
        area = ds.event_area.sel(year=YEARS).load()
    with xr.open_dataset(cell["requests"]) as ds:
        wood = ds.Q_sec_harvest.sel(year=YEARS).load()
    return area, wood


def arm_read(directory, ids, hist, inputs, event_groups, *, original_baseline=False):
    area, q = inputs
    clear, clear_to_nonforest, nonforest, planting = event_groups
    result = {}
    raw_years = WINDOW if original_baseline else YEARS
    with xr.open_dataset(directory / "annual_summary.nc") as stored, \
            xr.open_dataset(directory / "detailed_age_annual.nc") as detail, \
            xr.open_dataset(directory / "parameters.nc") as params:
        check_ids(stored, ids, raw_years)
        check_ids(detail, ids, YEARS)
        check_ids(params, ids)
        annual = stored.sel(year=YEARS)
        raw, temperature, offset = align_t(annual, hist)
        uptake = summed(annual.D_Fland - annual.D_Eluc, ("config", "year")).values
        np.testing.assert_array_equal(np.isfinite(temperature) & np.isfinite(uptake).all(axis=1)[:, None], True)
        result["raw"], result["temperature"], result["uptake"] = raw, temperature, uptake
        result["temperature_offset_K"] = offset
        result["peak_year"] = WINDOW[temperature.argmax(axis=1)]
        result["peak_aligned_K"] = temperature.max(axis=1)
        result["peak_raw_K"] = raw.max(axis=1)
        result["T2099_aligned_K"] = temperature[:, -1]
        result["T2099_raw_K"] = raw[:, -1]
        request = annual.rf_sec_agb_request
        delivered = annual.rf_sec_agb_achieved
        gap = annual.rf_sec_agb_shortfall
        close((request - q).values, np.zeros_like(request), "Changed original standing-harvest requests")
        close((request - delivered).values, gap.values, "Regional/annual standing-harvest balance")
        require(float(gap.min()) >= -TOL and float(delivered.min()) >= -TOL, "Negative standing-harvest service")
        close((annual.rf_sec_agb_removed_W + params.k_F_AG * annual.rf_sec_agb_removed_F).values,
              delivered.values, "Above-ground projection of actual standing removals")
        close((annual.rf_sec_agb_removed_W + annual.rf_sec_agb_removed_F).values,
              (annual.rf_sec_agb_HWP + annual.rf_sec_agb_CWD + annual.rf_sec_agb_soil).values,
              "Carbon transfer from standing removals")
        for key, value in (("Q_requested_PgC", request), ("Q_delivered_PgC", delivered),
                           ("Q_shortfall_PgC", gap), ("standing_area_Mha", annual.rf_sec_agb_area)):
            result[key] = summed(value).values
        result["Q_shortfall_region_year_count"] = summed(gap > TOL).values

        # Read each physical ledger once; repeated on-disk event indexing
        # would decompress the same member and time blocks for each group.
        actual = detail.event_selected_area_Mha.load()
        for key, events in (("secondary_clear", clear), ("clearing_to_nonforest", clear_to_nonforest),
                            ("nonforest_supply", nonforest), ("nonforest_to_forest", planting)):
            requested, executed = xr.broadcast(area.sel(event=events), actual.sel(event=events))
            missing = requested - executed
            require(float(missing.min()) >= -TOL, f"Area request exceeded: {directory} {key}")
            result[f"{key}_requested_Mha"] = summed(requested).values
            result[f"{key}_executed_Mha"] = summed(executed).values
            result[f"{key}_shortfall_Mha"] = summed(missing.where(missing > TOL, 0.)).values
            result[f"{key}_shortfall_region_year_count"] = summed(missing.sum("event", skipna=False) > TOL).values

        if "secondary_conversion_area_Mha" in detail:
            cancellation = detail.secondary_conversion_area_Mha.load()
            for key, events in (("secondary_clear", clear), ("clearing_to_nonforest", clear_to_nonforest)):
                targets = [event.split("_to_", 1)[1] for event in events]
                ledger = cancellation.sel(destination_class=targets)
                proposed = ledger.sel(activity_support="original_proposal", drop=True)
                worked = ledger.sel(activity_support="actual", drop=True)
                cancelled = ledger.sel(activity_support="cancelled", drop=True)
                close((proposed - worked).values, cancelled.values, "Secondary clearance cancellation balance")
                close(worked.sum("destination_class", skipna=False).values,
                      actual.sel(event=events).sum("event", skipna=False).values,
                      "Observed secondary clearance and cancellation ledger differ")
                result[f"{key}_cancelled_Mha"] = summed(cancelled).values
            supply = detail.nonforest_activity_area_Mha.load()
            close((supply.sel(supply_accounting="original_request") -
                   supply.sel(supply_accounting="actual")).values,
                  supply.sel(supply_accounting="unmet").values, "Nonforest supply balance")
            close(summed(supply.sel(supply_accounting="actual")).values,
                  result["nonforest_supply_executed_Mha"], "Observed nonforest supply differs from Cancel ledger")

        event_carbon = detail.event_source_age_carbon_PgC.load()
        age_area = detail.event_source_age_area_Mha.load()
        for process in ("conversion_clear", "standing_secondary_harvest"):
            tissues = event_carbon.sel(event_process=process)
            age = summed(age_area.sel(event_process=process), ("config", "detailed_age_group"))
            wood = summed(tissues.sel(tissue="W"), ("config", "detailed_age_group"))
            live = summed(tissues, ("config", "detailed_age_group"))
            product = {"executed_area_Mha": age, "removed_wood_PgC": wood, "removed_live_WF_PgC": live}
            if process == "standing_secondary_harvest":
                agb = tissues.sel(tissue="W") + params.k_F_AG * tissues.sel(tissue="F")
                close(agb.sum("detailed_age_group", skipna=False).values, delivered.values,
                      "Delivered standing AGB and age ledger differ")
                product["removed_aboveground_live_PgC"] = summed(agb, ("config", "detailed_age_group"))
            for field, values in product.items():
                for group in values.detailed_age_group.values:
                    result[f"{process}__{field}__{group}"] = values.sel(detailed_age_group=group).values

    service = directory / "land_and_wood_services.nc"
    if service.exists():
        with xr.open_dataset(service) as ds:
            check_ids(ds, ids, YEARS)
            tot = ds.gross_conversion_requested_Mha.load()
            work = ds.gross_conversion_executed_Mha.load()
            difference = ds.gross_conversion_unmet_Mha.load()
            close((tot - work).values, difference.values, "Shift conversion area balance")
            close((tot - area.sel(event=ds.event)).values, np.zeros_like(tot), "Shift original requests differ")
            close(work.values, actual.sel(event=ds.event).transpose(*work.dims).values,
                  "Shift observed areas differ from recorded services")
            for name, field in (("requested", "requested"), ("delivered", "delivered"), ("unmet", "shortfall")):
                close(summed(ds[f"secondary_wood_{name}_PgC"]).values, result[f"Q_{field}_PgC"],
                      "Shift standing harvest service")
    return result


def products(directory, ids, history_dir, plan, report):
    """Inspect all new numeric outputs. Compare inherited halogen masks to their parent."""
    from netCDF4 import Dataset
    names = {"annual_summary": YEARS, "final_state": None, "parameters": None, "detailed_age_annual": YEARS}
    if (directory / "land_and_wood_services.nc").is_file():
        names.update(detailed_age_native_steps=None, land_and_wood_services=YEARS)
    masks = {}
    for name, years in names.items():
        path = directory / f"{name}.nc"
        with Dataset(path) as ds:
            ds.set_auto_mask(False)
            require(ds.variables["source_config"][:].tolist() == ids, f"Wrong member IDs: {path}")
            np.testing.assert_array_equal(ds.variables["config"][:], C_POS)
            for attribute in ("run_identity", "plan_identity", "history_run_identity"):
                require(ds.getncattr(attribute) == report[attribute], f"Wrong {attribute}: {path}")
            if years is not None:
                np.testing.assert_array_equal(ds.variables["year"][:], years)
            if name == "final_state":
                require(int(ds.variables["year"][...]) == 2099, f"Truncated final state: {path}")
            if name == "detailed_age_native_steps":
                np.testing.assert_array_equal(ds.variables["left"][:], np.arange(2022, 2099, 0.5))
                np.testing.assert_array_equal(ds.variables["right"][:], np.arange(2022.5, 2099.5, 0.5))
            for field, var in ds.variables.items():
                if var.dtype is str or np.dtype(var.dtype).kind != "f":
                    continue
                chunks = var.chunking()
                index = [slice(None)] * var.ndim
                step = max(1, 4_000_000 // max(1, int(np.prod(var.shape[1:]))))
                if isinstance(chunks, list) and var.ndim:
                    step = max(chunks[0], (step // chunks[0]) * chunks[0])
                for first in range(0, var.shape[0] if var.ndim else 1, step):
                    if var.ndim:
                        index[0] = slice(first, first + step)
                    v = np.asarray(var[tuple(index)])
                    if np.isfinite(v).all():
                        continue
                    require("halo" in field.lower() or field in ("n_Cl", "n_Br", "p_fracrel"),
                            f"Unexpected nonfinite values in {path}:{field}")
                    require(name in ("final_state", "parameters") and not np.isinf(v).any(),
                            f"Nonfinite values in active solution or infinity in {path}:{field}")
                    with Dataset(history_dir / path.name) as parent:
                        parent.set_auto_mask(False)
                        orig = np.asarray(parent.variables[field][tuple(index)])
                        np.testing.assert_array_equal(np.isnan(v), np.isnan(orig),
                                                      err_msg=f"Changed inherited mask in {path}:{field}")
                    masks[f"{name}:{field}"] = masks.get(f"{name}:{field}", 0) + int(np.isnan(v).sum())

    with xr.open_dataset(history_dir / "parameters.nc") as before, \
            xr.open_dataset(directory / "parameters.nc") as after:
        require(set(before.data_vars) == set(after.data_vars), "Output parameter schema changed")
        for field in before.data_vars:
            a, b = xr.align(after[field], before[field], join="exact")
            np.testing.assert_array_equal(a.transpose(*b.dims).values, b.values,
                                          err_msg=f"Changed historical joint parameters: {directory}:{field}")
    with xr.open_dataset(history_dir / "final_state.nc") as before, \
            xr.open_dataset(directory / "final_state.nc") as after:
        def area(ds):
            return (ds.rf_A_primary + ds.rf_A_forest.sum(("forest_class", "birth_time"), skipna=False)
                    + ds.rf_A_nonforest.sum("nonforest_class", skipna=False)).load()
        a, b = area(after), area(before)
        diff = abs(a - b)
        require(bool((diff <= 1e-10 * b + 1e-12).all()), f"Land conservation failed: {directory}")
        area_max = float(diff.max())
    batches = report["batches"]
    require(len(batches) == 50 and all(b["status"] == "complete" and b["members"] == 10
                                      and b["run_identity"] == report["run_identity"]
                                      and b["history_run_identity"] == report["history_run_identity"]
                                      for b in batches), f"Incomplete batch audit: {directory}")
    np.testing.assert_array_equal([i for b in batches for i in b["source_config"]], ids)
    values = [b["diagnostics"] for b in batches]
    require(all(0 <= v["maximum_cumulative_budget_residual_PgC"] <= v["budget_diagnostic_tolerance_PgC"]
                and v["minimum_state"] >= -1e-10 for v in values), f"Failed batch carbon conservation: {directory}")
    require(all(b["solved_atmosphere"]["solved"] and all(b["solved_atmosphere"]["finite"].values()) for b in batches),
            f"Atmosphere audit failed: {directory}")
    roundoff = [b["temporary_area_roundoff"] for b in batches if "temporary_area_roundoff" in b]
    if "area_roundoff_limit_Mha" in plan:
        require(len(roundoff) == 50 and all(0 <= r["maximum_abs_Mha"] <= plan["area_roundoff_limit_Mha"]
                                           for r in roundoff), f"Temporary area roundoff overflow: {directory}")
    return {
        "path": str(directory), "plan_identity": plan["plan_identity"], "run_identity": report["run_identity"],
        "temporary_area_roundoff_cells": sum(r["negative_cells"] for r in roundoff),
        "max_abs_temporary_area_roundoff_Mha": max((r["maximum_abs_Mha"] for r in roundoff), default=0.),
        "history_run_identity": report["history_run_identity"], "members": 500, "years": [2023, 2099],
        "max_abs_regional_land_residual_Mha": area_max, "inherited_optional_halogen_nan_counts": masks,
        "max_abs_cumulative_carbon_residual_PgC": max(v["maximum_cumulative_budget_residual_PgC"] for v in values),
        "max_carbon_residual_over_tolerance": max(v["maximum_cumulative_budget_residual_PgC"] /
                                                  v["budget_diagnostic_tolerance_PgC"] for v in values),
        "max_reported_step_residual_rate_PgC_per_year":
            max(v["maximum_reported_step_residual_rate_PgC_per_year"] for v in values),
    }


def source_for(scenario, family, arm, cutoff, *, only_ready=False):
    if family == "Cancel":
        name = "land_supply_limited_young_retention"
        if arm == "H0" and cutoff != 40:
            root = OUT / "cancel"
        else:
            root = FORMAL / name
        plan = check_plan(root / "PLAN.json")
        cell = next(c for c in plan["cells"] if c["scenario"] == scenario and c["history_arm"] == arm
                    and c["cutoff_years"] == cutoff)
        path = Path(cell["output"])
        rid = identity(dict(plan_identity=plan["plan_identity"], cell=cell["cell"]))
        status = "passed_supply_limited_young_protection"
    else:
        if cutoff == 10:
            root = FORMAL / "p1_source_age_redistribution"
        else:
            candidates = [
                OUT / f"shift_{cutoff}",
                OUT / f"shift_{cutoff}_capacity_limited",
                *OUT.glob(f"shift_roundoff_retry/cutoffs_*/shift_{cutoff}"),
            ]
            published = [p for p in candidates if (p / scenario / "report.json").exists()]
            if only_ready and not published:
                return None
            require(len(published) == 1, f"Expected one published result for {scenario}/Shift/{cutoff}: {published}")
            root = published[0]
        plan = check_plan(root / "PLAN.json")
        require(plan["cutoff_years"] == cutoff, "Wrong Shift cutoff")
        cell = next(c for c in plan["cells"] if c["scenario"] == scenario)
        path = root / scenario
        rid = identity(dict(plan=plan["plan_identity"], scenario=scenario))
        status = "passed_p1_redistribution"
    report_path = path / "report.json"
    if only_ready and not report_path.is_file():
        return None
    report = read(report_path)
    require(report["status"] == status and report["members"] == 500
            and report["run_identity"] == rid and report["plan_identity"] == plan["plan_identity"],
            f"Run identity or completion differs: {path}")
    return path, plan, cell, report


def paired(scenario, family, arm, cutoff, ids, policy, baseline, shared_peak):
    table = dict(scenario=scenario, policy=family, production=arm, cutoff_years=cutoff,
                 member_position=C_POS, source_config=ids, H0_baseline_peak_year=shared_peak)
    uptake = policy["uptake"] - baseline["uptake"]
    table["delta_prepeak_net_uptake_PgC"] = (uptake * (YEARS <= baseline["peak_year"][:, None])).sum(axis=1)
    table["delta_prepeak_through_H0_peak_net_uptake_PgC"] = (uptake * (YEARS <= shared_peak[:, None])).sum(axis=1)
    table["delta_total_net_uptake_PgC"] = uptake.sum(axis=1)
    table["delta_postpeak_net_uptake_PgC"] = table["delta_total_net_uptake_PgC"] - table["delta_prepeak_net_uptake_PgC"]
    table["delta_Q_delivered_pct"] = 100 * (policy["Q_delivered_PgC"] / baseline["Q_delivered_PgC"] - 1)
    cancelled = policy.get("clearing_to_nonforest_cancelled_Mha", np.zeros(len(ids)))
    table["policy_clearance_rule_area_Mha"] = cancelled if family == "Cancel" else policy["clearing_to_nonforest_executed_Mha"]
    for name in ("secondary_clear", "clearing_to_nonforest"):
        table[f"policy_{name}_cancelled_Mha"] = policy.get(f"{name}_cancelled_Mha", np.zeros(len(ids)))
    for field, values in policy.items():
        if values.ndim != 1:
            continue
        table[f"policy_{field}"] = values
        if field in baseline:
            table[f"baseline_{field}"] = baseline[field]
            table[f"delta_{field}"] = values - baseline[field]
    for group, lower in AGES.items():
        if lower < cutoff:
            require(np.max(abs(policy[f"standing_secondary_harvest__removed_aboveground_live_PgC__{group}"])) < TOL,
                    f"Underage standing harvest in {scenario}/{family}/{arm}/{cutoff}")
    result = pd.DataFrame(table)
    require(np.isfinite(result.select_dtypes("number").to_numpy()).all(), "Nonfinite matched statistic")
    return result


def interaction_for(h0, h1):
    k = ["scenario", "cutoff_years", "member_position", "source_config"]
    require(h0[k].equals(h1[k]), "Cancel interaction member mismatch")
    columns = {name: h0[name] for name in k}
    for metric in [c for c in h0 if c.startswith("delta_")]:
        columns[f"H0_effect_{metric[6:]}"] = h0[metric]
        columns[f"H1_effect_{metric[6:]}"] = h1[metric]
        columns[f"interaction_{metric[6:]}"] = h1[metric] - h0[metric]
    return pd.DataFrame(columns)


def summary(table, grouping):
    columns = [c for c in table.select_dtypes("number") if c not in [*grouping, "member_position", "source_config"]]
    chunks = []
    for key, rows in table.groupby(grouping, sort=False):
        require(len(rows) == 500, f"Wrong summary population: {key}")
        values = rows[columns].quantile([0.05, 0.5, 0.95]).T.set_axis(["p05", "median", "p95"], axis=1)
        values.index.name = "metric"
        chunks.append(values.reset_index().assign(**dict(zip(grouping, key)), n=500))
    return pd.concat(chunks, ignore_index=True)[[*grouping, "metric", "n", "median", "p05", "p95"]]


def cached_run(kind, rid, build, *args, **kwargs):
    """Reuse extraction or validation of an immutable published run in this analysis."""
    root = OUT / ".analysis_cache" / ANALYSIS_SHA256
    root.mkdir(parents=True, exist_ok=True)
    numeric = kind == "arm"
    path = root / f"{kind}_{rid}.{'npz' if numeric else 'json'}"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            if numeric:
                with np.load(path, allow_pickle=False) as data:
                    return dict(data)
            return read(path)
        value = build(*args, **kwargs)
        with TemporaryDirectory(prefix=".pending-", dir=root) as scratch:
            pending = Path(scratch) / path.name
            if numeric:
                np.savez(pending, **value)
            else:
                pending.write_text(json.dumps(value))
            pending.rename(path)
        return value


def main():
    global OUT
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true", help="Compare one existing Shift and two existing Cancel arms only")
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--ready", action="store_true", help="Process published cases while remaining jobs finish")
    cli.add_argument("--supplement-root", type=Path, default=OUT, help="Root containing the additional threshold runs")
    args = cli.parse_args()
    OUT = args.supplement_root
    source = check_plan(FORMAL / "own_history_sources/PLAN.json")
    ids = source["source_config"]
    event_groups = tuple(event_lists())
    tables, interactions, audits = [], [], []
    scenarios = SCENARIOS[:1] if args.smoke else SCENARIOS
    matrix = [("Cancel", "H0", CUTOFFS), ("Cancel", "H1", CUTOFFS), ("Shift", "H1", CUTOFFS)]
    if args.smoke:
        matrix = [("Cancel", "H0", (40,)), ("Cancel", "H1", (40,)), ("Shift", "H1", (10,))]

    # netCDF4 is not thread-safe. Keep independent readers in separate processes.
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks, baselines = {}, {}
        for scenario in scenarios:
            inputs = inputs_for(scenario, source)
            source_cell = next(c for c in source["cells"] if c["scenario"] == scenario)
            histories, hist_paths = {}, {}
            for arm, role, mode in (("H0", "reference", "off"), ("H1", "comparison", "on")):
                history_dir = Path(source["histories"][role]["path"])
                hist_paths[arm] = history_dir
                with xr.open_dataset(history_dir / "annual_summary.nc") as ds:
                    check_ids(ds, ids)
                    histories[arm] = ds[["D_Tg"]].sel(year=slice(2013, 2022)).load()
                baselines[scenario, arm] = pool.submit(
                    cached_run, "arm", source_cell[f"{role}_{mode}_identity"], arm_read,
                    Path(source_cell[f"{role}_{mode}"]), ids, histories[arm],
                    inputs, event_groups, original_baseline=True)
            for family, arm, cutoffs in matrix:
                role = "reference" if arm == "H0" else "comparison"
                key = f"{role}_{'off' if arm == 'H0' else 'on'}"
                for cutoff in cutoffs:
                    case = source_for(scenario, family, arm, cutoff, only_ready=args.ready)
                    if case is None:
                        continue
                    path, plan, cell, report = case
                    require(plan["source_config"] == ids and report["history_run_identity"] ==
                            source["histories"][role]["run_identity"], f"Wrong management population or parent: {path}")
                    require(cell["forcing"] == source_cell["forcing"] and cell["requests"] == source_cell["requests"]
                            and cell.get("baseline_run_identity", cell.get(f"{key}_identity")) == source_cell[f"{key}_identity"],
                            f"Wrong management forcing, requests or baseline: {path}")
                    job = pool.submit(cached_run, "arm", report["run_identity"], arm_read,
                                      path, ids, histories[arm], inputs, event_groups)
                    tasks[scenario, family, arm, cutoff] = (job, report["run_identity"], source_cell[f"{key}_identity"])
                    if path.is_relative_to(OUT):
                        audits.append(pool.submit(cached_run, "audit", report["run_identity"], products,
                                                  path, ids, hist_paths[arm], plan, report))
        results = {}
        for (scenario, family, arm, cutoff), (job, policy_id, baseline_id) in tasks.items():
            policy = job.result()
            baseline = baselines[scenario, arm].result()
            common_peak = baselines[scenario, "H0"].result()["peak_year"]
            table = paired(scenario, family, arm, cutoff, ids, policy, baseline, common_peak)
            table["policy_run_identity"] = policy_id
            table["baseline_run_identity"] = baseline_id
            tables.append(table)
            results[scenario, family, arm, cutoff] = table
            print(f"Extracted {scenario} {family} {arm} {cutoff}", flush=True)
        if args.ready:
            audit = [task.result() for task in audits]
            print(f"Processed {len(results)} published policy runs and validated {len(audit)} new runs.",
                  flush=True)
            return
        cutoffs = (40,) if args.smoke else CUTOFFS
        interactions.extend(interaction_for(results[scenario, "Cancel", "H0", cutoff],
                                            results[scenario, "Cancel", "H1", cutoff])
                            for scenario in scenarios for cutoff in cutoffs)
        audit = [task.result() for task in audits]
    paired_rows = pd.concat(tables, ignore_index=True)
    interaction_rows = pd.concat(interactions, ignore_index=True)
    require(not paired_rows.isna().any().any() and not interaction_rows.isna().any().any(),
            "Missing CSV values")
    summaries = summary(paired_rows, KEYS)
    interactions_summary = summary(interaction_rows, ["scenario", "cutoff_years"])
    if args.smoke:
        print(summaries.loc[summaries.metric.isin(["delta_peak_aligned_K", "delta_Q_delivered_pct",
                                                   "policy_clearing_to_nonforest_shortfall_Mha"])].to_string(index=False))
        return
    require(len(paired_rows) == 12000 and len(interaction_rows) == 4000 and len(audit) == 12,
            "Incomplete management matrix")
    destination = OUT / "analysis"
    require(not destination.exists(), f"Analysis is already published: {destination}")
    with TemporaryDirectory(prefix=".analysis-", dir=OUT) as scratch:
        staged = Path(scratch) / "analysis"
        staged.mkdir()
        paired_rows.to_csv(staged / "paired_members.csv.gz", index=False)
        summaries.to_csv(staged / "summary.csv", index=False)
        interaction_rows.to_csv(staged / "cancel_interaction_members.csv.gz", index=False)
        interactions_summary.to_csv(staged / "cancel_interaction_summary.csv", index=False)
        (staged / "audit.json").write_text(json.dumps(dict(status="passed", new_configurations=12,
            new_member_trajectories=6000, member_rows=len(paired_rows), interaction_rows=len(interaction_rows),
            analysis_script_sha256=ANALYSIS_SHA256,
            configurations=audit), indent=2) + "\n")
        staged.rename(destination)
    shutil.rmtree(OUT / ".analysis_cache" / ANALYSIS_SHA256)


if __name__ == "__main__":
    main()
