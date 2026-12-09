#!/usr/bin/env python3
"""Verify completed forest-age integrations and their published statistics in place."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import sys
import xarray as xr


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workflows.prepare_regional_forest_age_inputs import (
    COHORT_RENEWAL_INPUTS, COHORT_RENEWAL_SCHEMA, WOOD_MAINTENANCE_SENSITIVITIES,
)

SCENARIOS = ("H", "HL", "M", "VL", "LN")
OVERSHOOT = ("VL", "LN")
ATMOSPHERES = ("emissions", "concentration")
PRODUCTIONS = {"H0": "off", "H1": "on"}
MAINTENANCE_ARMS = {f"H1_{selector}": load for selector, load in WOOD_MAINTENANCE_SENSITIVITIES.items()}
SPINUP_ARMS = (*PRODUCTIONS, *MAINTENANCE_ARMS)
HISTORY_ARMS = {"emissions": SPINUP_ARMS, "concentration": tuple(PRODUCTIONS)}
DEFAULT_MAINTENANCE = .32
PRODUCTION_MODEL = COHORT_RENEWAL_SCHEMA
FUTURE_YEARS = np.arange(2023, 2100)
WINDOW_YEARS = np.arange(2022, 2100)
BIRTH_SLOTS = np.arange(-1149.5, 2099., 1.)
LAND_STATE = ("rf_A_primary", "rf_A_forest", "rf_W_forest", "rf_F_forest", "rf_W_nat",
              "rf_C_cwd", "rf_C_soil", "rf_C_hwp", "rf_ref_live")
LAND_ANNUAL = ("D_Fland", "D_Eluc", "rf_NPP", "rf_budget_residual", "rf_renewed_area",
               "rf_renewal_attributed_fire", "rf_renewal_attributed_mortality")
CLIMATE = ("D_Tg", "D_CO2")
NPP_DIAGNOSTICS = ("rf_sec_min_u", "rf_sec_max_g", "rf_prim_u_clamped_area_frac")
AGE_DETAIL = ("age_area_Mha", "age_live_carbon_PgC", "age_actual_NPP_PgC_yr", "age_direct_NPP_PgC_yr",
              "direct_NPP_by_birth_origin_PgC_yr")
FAMILY_CASES = {
    "birth_source_age_response": ("passed_birth_source_response", {"01": "post2022_only", "10": "existing_only"}),
    "wood_maintenance_sensitivity": ("passed_wood_maintenance_sensitivity",
                                     {mode: mode for mode in WOOD_MAINTENANCE_SENSITIVITIES}),
    "land_supply_limited_young_retention": ("passed_supply_limited_young_protection",
                                          {**{("H1", age): f"protect_under_{age}" for age in (10, 20, 30, 40)},
                                           ("H0", 40): "H0/protect_under_40"}),
    "p1_source_age_redistribution": ("passed_p1_redistribution", {10: ""}),
}
P1_SERVICES = ("gross_conversion_requested_Mha", "gross_conversion_executed_Mha", "gross_conversion_unmet_Mha",
               "secondary_wood_requested_PgC", "secondary_wood_delivered_PgC", "secondary_wood_unmet_PgC")


class Pending(Exception):
    """An execution has a nonterminal or unpublished report."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    record = json.loads(path.read_text())
    require(isinstance(record, dict), f"Expected a JSON object: {path}")
    return record


def passed(directory, expected, filename="report.json"):
    path = directory / filename
    progress = directory / "status.json"
    source = progress if not path.exists() and progress.exists() else path
    try:
        record = read_json(source)
    except json.JSONDecodeError:
        if source == progress and source != path:
            raise Pending(f"{source}: status update in progress")
        raise
    status = record.get("status")
    if status in {"running", "resuming", "publishing", "area_consequences", "prepared_not_run"}:
        count = len(record.get("completed_batches", []))
        first = next(iter(sorted((directory / "batches").glob("000_*/status.json"))), None)
        observation = ""
        if first:
            try:
                sampled = read_json(first)
                intervals = sampled.get("windows") or sampled.get("phases") or []
                if intervals:
                    observation = f", first batch reached {intervals[-1]['end']}"
            except (OSError, ValueError):
                pass
        raise Pending(f"{path}: {status}, {count} recorded batches{observation}")
    require(status == expected, f"{path}: expected {expected}, found {status}: {record.get('error', '')}")
    return record


@lru_cache(maxsize=128)
def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check_axes(data, axes, path):
    for key, expected in axes.items():
        require(key in data and np.array_equal(data[key].values, expected), f"Unexpected {key} at {path}")


def active_process(record):
    try:
        command = (Path("/proc") / str(record["pid"]) / "cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError, PermissionError, KeyError):
        return False
    return os.fsencode(record["script"]) in command


class Audit:
    def __init__(self, root, code_commit, historical_code_commit=None):
        self.root = root
        self.results = root / "outputs/age_module"
        self.inputs = root / COHORT_RENEWAL_INPUTS.relative_to(ROOT)
        self.input_manifest = read_json(self.inputs / "manifest.json")
        self.input_id = digest(self.inputs / "manifest.json")
        monitor = self.results / "verification/status.json"
        self.monitor = read_json(monitor) if monitor.is_file() else {}
        self.commit = self.resolve_revision(code_commit or self.monitor.get("code_commit"))
        self.historical_commit = self.resolve_revision(historical_code_commit) if historical_code_commit else self.commit
        if self.monitor.get("code_commit"):
            require(self.monitor["code_commit"] == self.commit, "Matrix monitor uses a different future code revision")
        original = pd.read_csv(root / "inputs/ensemble/ordered_members.csv")
        self.ids = original.source_config.to_numpy(dtype=np.int64)
        require(np.array_equal(original.member_position, np.arange(500)) and len(set(self.ids)) == 500,
                "Original member table does not contain the ordered 500 members")
        if self.monitor.get("input_manifest_sha256"):
            require(self.monitor["input_manifest_sha256"] == self.input_id,
                    "Matrix monitor uses a different input manifest")
        require(self.ids.tolist() == self.input_manifest["source_config"] and
                hashlib.sha256(self.ids.astype("<i8").tobytes()).hexdigest() ==
                self.input_manifest["ordered_source_ids_sha256"], "Prepared inputs changed member IDs or order")
        require(self.input_manifest["schema"] == PRODUCTION_MODEL, "Incorrect prepared input schema")
        require(self.input_manifest["wood_maintenance_load"] == DEFAULT_MAINTENANCE,
                "Incorrect prepared default wood-maintenance load")
        with xr.open_dataset(self.inputs / "primary_parameters.nc", cache=False) as original:
            self.regions = original.reg_land.values
        require(len(self.regions) == len(set(self.regions)) == 11, "Unexpected native region labels")
        self.report_rows = []

    def resolve_revision(self, revision):
        if revision:
            return subprocess.check_output(
                ["git", "rev-parse", revision + "^{commit}"], cwd=self.root, text=True).strip()
        return None

    def record(self, group, name, directory, check):
        row = dict(group=group, case=name, path=str(directory.relative_to(self.root)), state="complete")
        try:
            result = check()
            if result:
                row.update(result)
        except Pending as error:
            row.update(state="running", detail=str(error))
        except FileNotFoundError as error:
            row.update(state="missing", detail=str(error.filename or error))
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, IndexError,
                AssertionError, StopIteration, subprocess.CalledProcessError) as error:
            row.update(state="invalid", detail=str(error))
        self.report_rows.append(row)

    def product(self, path, *, axes=None, fields=(), attrs=None):
        with xr.open_dataset(path, decode_times=False, cache=False) as data:
            expected_axes = {"config": np.arange(500), "source_config": self.ids, **(axes or {})}
            if "reg_land" in data.dims:
                expected_axes["reg_land"] = self.regions
            check_axes(data, expected_axes, path)
            absent = sorted(set(fields) - set(data))
            require(not absent, f"Missing fields {absent} at {path}")
            attributes = {} if attrs is None else attrs
            for key, expected in attributes.items():
                value = data.attrs.get(key)
                if key == "run_identity" and value is None:
                    value = data.attrs.get("scientific_run_identity")
                require(value == expected, f"Unexpected {key} at {path}")
            # Read only boundary values for core fields. Dense age and stock arrays
            # are checked via their declarations and axes, without materializing them.
            sampled = ("D_CO2", "D_Tg", "D_Fland", "D_Eluc", "rf_NPP", "rf_budget_residual",
                       "rf_ref_live", "rf_A_forest", "rf_W_forest", "rf_F_forest", "rf_W_nat",
                       "rf_renewed_area")
            for name in sampled:
                if name not in fields:
                    continue
                value = data[name]
                take = {dim: [0, value.sizes[dim] - 1] for dim in ("config", "year") if dim in value.dims}
                if "birth_time" in value.dims:
                    take["birth_time"] = [0, value.sizes["birth_time"] // 2, value.sizes["birth_time"] - 1]
                data_sample = value.isel(take).values
                require(np.isfinite(data_sample).all(), f"Nonfinite sample of {name} at {path}")
                if name in ("rf_A_forest", "rf_W_forest", "rf_F_forest", "rf_W_nat"):
                    require(np.all(data_sample >= -1e-10), f"Negative sample of {name} at {path}")

    def run_report(self, directory, expected, *, baseline=False, expected_commit=None):
        report = passed(directory, expected)
        require(report.get("members") == 500 and report.get("run_identity"), f"Incomplete run report: {directory}")
        if "source_config" in report:
            require(report["source_config"] == self.ids.tolist(), f"Report member order differs: {directory}")
        if baseline:
            revision = expected_commit or self.commit
            require(revision and report.get("code_commit") == revision, f"Unexpected code revision: {directory}")
            require(report["configuration"]["production_model"] == PRODUCTION_MODEL, f"Unexpected model: {directory}")
        return report

    def spinup(self, directory, arm):
        report = self.run_report(directory, "passed_dynamic_spinup", baseline=True,
                                 expected_commit=self.historical_commit)
        config = report["configuration"]
        require(report["input_manifest"]["sha256"] == self.input_id
                and config["age_production"] == PRODUCTIONS.get(arm, "on")
                and config["wood_maintenance_load"] == MAINTENANCE_ARMS.get(arm, DEFAULT_MAINTENANCE),
                f"Incorrect spin-up inputs or arm: {directory}")
        require((report["start_year"], report["end_year"], report["birth_slots"]) == (-1150, 850, 2000),
                f"Incorrect PI calendar: {directory}")
        attrs = {"run_identity": report["run_identity"]}
        self.product(directory / "baseline_parameters.nc", fields=("rf_NBP_pi", "Aland_pi"), attrs=attrs)
        self.product(directory / "final_state.nc", axes={"year": 850, "birth_time": BIRTH_SLOTS[:2000],
                                                         "forest_class": ["secdf", "pltns", "primf"]},
                     fields=LAND_STATE, attrs=attrs)
        self.product(directory / "final_window_summary.nc", axes={"year": np.arange(750, 851)},
                     fields=("rf_NPP", "rf_NBP", "rf_budget_residual"), attrs=attrs)
        return attrs

    def history(self, directory, atmosphere, arm):
        report = self.run_report(directory, "passed_historical", baseline=True,
                                 expected_commit=self.historical_commit)
        config = report["configuration"]
        parent = read_json(self.results / "spinup" / arm / "report.json")
        production = PRODUCTIONS.get(arm, "on")
        require(report["spinup_identity"] == parent["run_identity"] and
                report["input_manifest"]["sha256"] == self.input_id and config["age_production"] == production and
                config["wood_maintenance_load"] == MAINTENANCE_ARMS.get(arm, DEFAULT_MAINTENANCE) and
                bool(config["emissions_driven"]) == (atmosphere == "emissions") and config["nt"] == 2,
                f"Incorrect history, spin-up or atmosphere: {directory}")
        attrs = {"run_identity": report["run_identity"]}
        self.product(directory / "parameters.nc", fields=("k_F_AG", "Aland_pi"), attrs=attrs)
        annual = LAND_ANNUAL + (NPP_DIAGNOSTICS if production == "on" else ())
        self.product(directory / "prehistory_summary.nc", axes={"year": np.arange(850, 1751)}, fields=annual, attrs=attrs)
        self.product(directory / "annual_summary.nc", axes={"year": np.arange(1750, 2023)},
                     fields=annual + CLIMATE, attrs=attrs)
        for name, year in (("checkpoints/state_1750.nc", 1750), ("checkpoints/state_2010.nc", 2010),
                           ("checkpoints/state_2020.nc", 2020), ("checkpoints/state_2022.nc", 2022),
                           ("final_state.nc", 2022)):
            self.product(directory / name, axes={"year": year, "birth_time": BIRTH_SLOTS}, attrs=attrs,
                         fields=LAND_STATE + (CLIMATE if year > 1750 else ()))
        return attrs

    def observation_2020(self, directory):
        summary = passed(directory, "complete_cohort_age_2020_evaluation", "summary.json")
        history = self.results / "historical_emissions/H1"
        parent = self.history_id("emissions", "H1")
        require(summary["year"] == 2020 and summary["model_members"] == 500
                and summary["model_production"] == PRODUCTION_MODEL
                and summary["model_run_identity"] == parent
                and self.source_path(summary["checkpoint"]) == (history / "checkpoints/state_2020.nc").resolve(),
                f"Evaluation must use the default emissions H1 2020 checkpoint: {directory}")
        self.member_table(directory / "model_regional_members_all500.csv", ("region",), (*self.regions, "GLOBAL"))
        return {"history_run_identity": parent}

    def history_id(self, atmosphere, arm):
        return read_json(self.results / f"historical_{atmosphere}" / arm / "report.json")["run_identity"]

    def future_report(self, atmosphere, scenario, arm):
        return read_json(self.results / f"future_{atmosphere}" / scenario / arm / "report.json")

    def scenario_sources(self, report, scenario):
        guard = report["harvest_supply_guard"]
        for name in ("forcing", "requests"):
            filename = f"future_{scenario.lower()}_{name}.nc"
            expected = self.inputs / "future" / filename
            expected_hash = self.input_manifest["outputs"][f"future/{filename}"]["sha256"]
            require(self.source_path(guard[f"prepared_{name}"]) == expected.resolve()
                    and guard[f"prepared_{name}_sha256"] == expected_hash and digest(expected) == expected_hash,
                    f"Incorrect prepared {scenario} {name}")
        return guard

    def source_path(self, value):
        return (self.root / value).resolve()

    def baseline_future(self, directory, atmosphere, scenario, arm):
        report = self.run_report(directory, "passed_future", baseline=True)
        cfg = report["configuration"]
        parent = self.history_id(atmosphere, arm)
        require((cfg["scenario"], cfg["atmosphere"], cfg["arm"], cfg["age_production"], cfg["history_run_identity"],
                 cfg["end_year"], cfg["nt"], cfg["wood_maintenance_load"]) ==
                (scenario, atmosphere, arm, PRODUCTIONS[arm], parent, 2099, 2, DEFAULT_MAINTENANCE),
                f"Incorrect path, inherited history or settings: {directory}")
        guard = self.scenario_sources(report, scenario)
        active = guard["working_copy"] or guard["prepared_forcing"]
        if "forcing" in cfg:
            require(self.source_path(cfg["forcing"]) == self.source_path(active) and self.source_path(active).is_file(),
                    f"Missing or mismatched effective future forcing: {directory}")
        other = "H1" if arm == "H0" else "H0"
        other_path = self.results / f"future_{atmosphere}" / scenario / other / "report.json"
        if other_path.is_file():
            other_guard = read_json(other_path)["harvest_supply_guard"]
            require(all(guard[name] == other_guard[name] for name in
                        ("prepared_forcing_sha256", "prepared_requests_sha256", "capped")),
                    f"Paired baseline drivers differ: {scenario}/{atmosphere}")
        attrs = {"run_identity": report["run_identity"]}
        self.future_products(directory, attrs, WINDOW_YEARS, on=arm == "H1", checkpoint=True)
        if atmosphere == "emissions" and (arm == "H1" or scenario in OVERSHOOT):
            self.detailed_products(directory, attrs, native=True)
        return attrs

    def future_products(self, directory, attrs, years, *, on, checkpoint=False):
        self.product(directory / "annual_summary.nc", axes={"year": years}, attrs=attrs,
                     fields=LAND_ANNUAL + CLIMATE + (NPP_DIAGNOSTICS if on else ()))
        self.product(directory / "parameters.nc", fields=("k_F_AG",), attrs=attrs)
        for name in ("final_state.nc", "checkpoints/state_2099.nc") if checkpoint else ("final_state.nc",):
            self.product(directory / name, axes={"year": 2099, "birth_time": BIRTH_SLOTS},
                         fields=LAND_STATE + CLIMATE, attrs=attrs)

    def detailed_products(self, directory, attrs, *, native=False, extra=()):
        self.product(directory / "detailed_age_annual.nc", axes={"year": FUTURE_YEARS}, attrs=attrs,
                     fields=AGE_DETAIL + ("true_birth_area_Mha", "natural_renewal_area_Mha") + extra)
        if native:
            path = directory / "detailed_age_native_steps.nc"
            left = np.arange(2022., 2099., .5)
            self.product(path, axes={"step": np.arange(154), "left": left, "right": left + .5},
                         fields=AGE_DETAIL, attrs=attrs)

    def load_plan(self, directory):
        path = directory / "PLAN.json"
        plan = read_json(path)
        require(plan["source_config"] == self.ids.tolist(), f"Plan member order differs: {path}")
        require(plan["plan_identity"] == identity({
            key: val for key, val in plan.items() if key not in ("plan_identity", "prepared_at_utc")
        }), f"Plan identity differs from its content: {path}")
        return plan

    def base_plan(self):
        return self.load_plan(self.results / "own_history_sources")

    def check_base_sources(self, plan, scenario):
        cell = next(value for value in plan["cells"] if value["scenario"] == scenario)
        for label, arm, key in (("comparison", "H1", "comparison_on"), ("reference", "H0", "reference_off")):
            parent = self.history_id("emissions", arm)
            future = self.future_report("emissions", scenario, arm)
            require(plan["histories"][label]["run_identity"] == parent
                    and cell[key + "_identity"] == future["run_identity"], f"Baseline plan has stale {scenario}/{arm} sources")
        for name in ("forcing", "requests"):
            require(digest(self.source_path(cell[name])) == cell[f"{name}_sha256"],
                    f"Baseline plan {scenario} {name} file changed")
        return cell

    def check_family(self, family, directory):
        plan = self.load_plan(directory)
        run = passed(directory, "complete", "execution_manifest.json")
        expected_count = 2 * len(FAMILY_CASES[family][1])
        require(plan["plan_identity"] == run["plan_identity"] and len(plan["cells"]) == expected_count,
                f"Family plan/execution differs: {directory}")
        if family in ("birth_source_age_response", "wood_maintenance_sensitivity"):
            require(run["completed_member_trajectories"] == 500 * expected_count, f"Incomplete family: {directory}")

    def variant(self, family, scenario, selector, directory):
        expected, _ = FAMILY_CASES[family]
        report = self.run_report(directory, expected)
        family_root = self.results / family
        plan = self.load_plan(family_root)
        base = self.base_plan()
        base_cell = self.check_base_sources(base, scenario)
        require(plan.get("parent_plan_identity", plan.get("base_plan_identity")) == base["plan_identity"],
                f"Variant does not use the current baseline plan: {directory}")
        protected = family == "land_supply_limited_young_retention"
        maintenance = family == "wood_maintenance_sensitivity"
        is_p1 = family == "p1_source_age_redistribution"
        if is_p1:
            cell = next(c for c in plan["cells"] if c["scenario"] == scenario)
            require(plan["cutoff_years"] == selector, f"Wrong P1 protection age: {directory}")
            arm = "H1"
            payload = {"plan": plan["plan_identity"], "scenario": scenario}
        else:
            if protected:
                arm, cutoff = selector
                cell = next(c for c in plan["cells"] if c["scenario"] == scenario
                            and c["history_arm"] == arm and c["cutoff_years"] == cutoff)
                payload = {"plan_identity": plan["plan_identity"], "cell": cell["cell"]}
                role = "comparison" if arm == "H1" else "reference"
                baseline = self.results / "future_emissions" / scenario / arm
                expected_baseline = self.future_report("emissions", scenario, arm)
                require(cell["production"] == PRODUCTIONS[arm] and cell["history_role"] == role
                        and self.source_path(cell["baseline"]) == baseline.resolve()
                        and cell["baseline_run_identity"] == expected_baseline["run_identity"],
                        f"Protection does not use its matched production baseline: {directory}")
            else:
                cell = next(c for c in plan["cells"] if c["scenario"] == scenario and c["selector"] == selector)
                arm = f"H1_{selector}" if maintenance else ("H0" if selector == "01" else "H1")
                payload = {"plan_identity": plan["plan_identity"], "scenario": scenario, "selector": selector}
                if maintenance:
                    role = selector
                    require(plan.get("birth_source_cutoff") is None and cell["history_role"] == role
                            and all(report[key] == cell[key] for key in
                                    ("history_arm", "history_directory", "history_run_identity", "wood_maintenance_load")),
                            f"Maintenance must continue its all-cohort history: {directory}")
            require(self.source_path(cell["output"]) == directory.resolve()
                    and report.get("source", report.get("configuration")) == cell,
                    f"Variant configuration or output path differs: {directory}")
        for name in ("forcing", "requests"):
            require(self.source_path(cell[name]) == self.source_path(base_cell[name]),
                    f"Variant {name} differs from the matched baseline: {directory}")
        parent = self.history_id("emissions", arm)
        if protected or maintenance:
            history = self.results / "historical_emissions" / arm
            planned_history = plan["histories"][role]
            require(cell["history_arm"] == planned_history["arm"] == arm
                    and self.source_path(cell["history_directory"]) == self.source_path(planned_history["path"]) == history.resolve()
                    and cell["history_run_identity"] == planned_history["run_identity"] == parent
                    and cell["wood_maintenance_load"] == MAINTENANCE_ARMS.get(arm, DEFAULT_MAINTENANCE),
                    f"Variant inherits a different history or wood-maintenance load: {directory}")
        require(report["history_run_identity"] == parent
                and report["plan_identity"] == plan["plan_identity"]
                and report["run_identity"] == identity(payload), f"Stale variant identity or history: {directory}")
        for name, expected_sha in plan.get("source_versions", {}).items():
            relative = Path(name)
            if len(relative.parts) == 1:
                relative = Path("workflows") / relative
            require(self.code_digest(relative) == expected_sha, f"Variant code fingerprint differs: {relative}")
        attrs = {"run_identity": report["run_identity"], "history_run_identity": parent,
                 "plan_identity": plan["plan_identity"]}
        self.future_products(directory, attrs, FUTURE_YEARS, on=not protected or arm == "H1")
        extra = ("nonforest_activity_area_Mha",) if protected else ()
        self.detailed_products(directory, attrs, native=is_p1, extra=extra)
        if is_p1:
            self.product(directory / "land_and_wood_services.nc", axes={"year": FUTURE_YEARS},
                         fields=P1_SERVICES, attrs=attrs)
        return {"run_identity": report["run_identity"], "history_arm": arm}

    @lru_cache(maxsize=64)
    def code_digest(self, path):
        require(bool(self.commit), f"Provide the frozen revision to check {path}")
        data = subprocess.check_output(["git", "show", f"{self.commit}:{path}"], cwd=self.root)
        return hashlib.sha256(data).hexdigest()

    def local(self, directory):
        report = passed(directory, "complete", "manifest.json")
        parent = self.history_id("emissions", "H1")
        configurations = [
            dict(experiment=label, schedule=schedule, age_production=production, wood_maintenance_load=load)
            for label, schedule, production, load in (
                ("L1", "pulse", "on", DEFAULT_MAINTENANCE), ("L2", "pulse", "off", DEFAULT_MAINTENANCE),
                ("L3", "distributed", "on", DEFAULT_MAINTENANCE), ("L4", "distributed", "off", DEFAULT_MAINTENANCE),
                *((f"L1_{selector}", "pulse", "on", load) for selector, load in WOOD_MAINTENANCE_SENSITIVITIES.items()),
            )
        ]
        require(report["kind"] == "formal_local_experiment"
                and report["schema"] == "natural-wood-v2-local-mechanism"
                and report["configuration_count"] == len(configurations) and report["configurations"] == configurations
                and report["complete_regional_parameter_columns"] == 5500 and report["complete_members"] == 500
                and report["history_run_identity"] == parent, f"Incomplete local mechanism suite: {directory}")
        relative = Path("workflows/run_idealized_age_mechanism.py")
        script_digest = self.code_digest(relative)
        require(digest(directory / "source_used.py") == report["source_script_sha256"] == script_digest,
                f"Local mechanism script differs: {directory}")
        axes = {key: [row[key] for row in configurations] for key in configurations[0]}
        axes["reg_land"] = self.regions
        for name, years, fields in (
                ("endpoints", np.arange(101), ("forest_area", "mean_forest_age", "initial_pasture_source_area_Mha")),
                ("fluxes", np.arange(1, 101), ("production", "net_uptake"))):
            self.product(directory / (name + "_all500.nc"), axes={**axes, "relative_year": years}, fields=fields,
                         attrs={"history_run_identity": parent, "source_script_sha256": script_digest})
        return {"configurations": len(configurations)}

    def member_table(self, path, keys, expected, fields=()):
        types = {"selector": str} if "selector" in keys else None
        table = pd.read_csv(path, usecols=[*keys, "source_config", *fields], dtype=types)
        groups = table.groupby(list(keys) if len(keys) > 1 else keys[0], sort=False, dropna=False)
        require(set(groups.groups) == set(expected), f"Unexpected or missing experimental cells: {path}")
        for label, values in groups:
            require(np.array_equal(values.source_config, self.ids), f"Unexpected member order for {label}: {path}")
        return table

    def baseline_statistics(self, directory):
        report = passed(directory, "complete", "summary.json")
        require(report["temperature_alignment"]["calibration_window"] == [2013, 2022]
                and report["temperature_alignment"]["observed_warming_K"] == 1.15
                and report["source_config"] == self.ids.tolist(), f"Incorrect temperature reference: {directory}")
        for role, arm in (("reference", "H0"), ("comparison", "H1")):
            require(report["historical_sources"][role]["identity"] == self.history_id("emissions", arm),
                    f"Statistics has a different {arm} history: {directory}")
            for scenario in SCENARIOS:
                run_id = self.future_report("emissions", scenario, arm)["run_identity"]
                require(report["future_sources"][scenario][role]["run_identity"] == run_id,
                        f"Divergent paired statistics source: {scenario}/{arm}")
        path = directory / "source_annual_paired_all500.nc"
        self.product(path, axes={"year": WINDOW_YEARS, "future_year": FUTURE_YEARS, "scenario": SCENARIOS,
                                 "arm": ["reference", "comparison"], "history_year": np.arange(2013, 2023)},
                     fields=("temperature_raw_K", "temperature_aligned_K", "history_temperature_raw_K",
                             "history_temperature_mean_K", "net_land_uptake_PgC_yr", "NPP_PgC_yr"))
        with xr.open_dataset(path, cache=False) as data:
            subset = data.isel(config=[0, 499])
            reference = subset.history_temperature_raw_K.mean("history_year")
            aligned = subset.temperature_raw_K - reference + 1.15
            np.testing.assert_allclose(subset.temperature_aligned_K, aligned, atol=1e-12, rtol=0.)
        self.member_table(directory / "paired_members_all500.csv", ("scenario",), SCENARIOS)
        stages = pd.read_csv(directory / "member_stage_carbon_all500.csv",
                             usecols=["scenario", "source_config", "stage", "years"])
        counts = stages.groupby(["scenario", "source_config"], sort=False).agg(
            total_years=("years", "sum"), rows=("stage", "size"), stages=("stage", "nunique"))
        require(len(counts) == 2500 and (counts.total_years == 77).all()
                and (counts.rows == 4).all() and (counts.stages == 4).all()
                and set(stages.scenario) == set(SCENARIOS) and set(stages.source_config) == set(self.ids),
                f"Paired phase table differs: {directory}")

    def variant_statistics(self, family, directory):
        plan = self.load_plan(self.results / family)
        summary = passed(directory, "complete", "summary.json")
        require(summary["plan_identity"] == plan["plan_identity"], f"Statistics uses a different plan: {directory}")
        if family == "birth_source_age_response":
            selectors = ("00", "10", "01", "11")
            require(sorted(entry["scenario"] for entry in summary["sources"]) == sorted(OVERSHOOT),
                    f"Incomplete birth statistics: {directory}")
            for entry in summary["sources"]:
                scenario = entry["scenario"]
                for selector in selectors:
                    if selector in ("00", "11"):
                        arm = "H0" if selector == "00" else "H1"
                        report = self.future_report("emissions", scenario, arm)
                    else:
                        leaf = FAMILY_CASES[family][1][selector]
                        report = read_json(self.results / family / scenario / leaf / "report.json")
                    require(entry["run_identities"][selector] == report["run_identity"],
                            f"Birth statistics uses stale {scenario}/{selector}")
            self.member_table(directory / "member_source_contrasts_all500.csv", ("scenario",), OVERSHOOT)
            self.member_table(directory / "arm_members_all500.csv", ("scenario", "selector"),
                              ((s, k) for s in OVERSHOOT for k in selectors))
            self.product(directory / "source_annual_four_arms_all500.nc",
                         axes={"year": WINDOW_YEARS, "future_year": FUTURE_YEARS,
                               "scenario": OVERSHOOT, "selector": selectors},
                         fields=("temperature_aligned_K", "temperature_raw_K", "net_land_uptake_PgC_yr"),
                         attrs={"plan_identity": plan["plan_identity"]})
        elif family == "land_supply_limited_young_retention":
            cells = {cell["cell"]: cell for cell in plan["cells"]}
            count = 2 * len(FAMILY_CASES[family][1])
            require(summary["formal_cells"] == len(cells) == count and summary["member_rows"] == 500 * count,
                    f"Incomplete protection statistics: {directory}")
            sources = summary["sources"]
            require(sorted(entry["cell"] for entry in sources) == sorted(cells),
                    f"Incomplete protection statistics sources: {directory}")
            for entry in sources:
                cell = cells[entry["cell"]]
                report = read_json(self.source_path(cell["output"]) / "report.json")
                arm = cell["history_arm"]
                baseline = self.future_report("emissions", cell["scenario"], arm)
                require(entry["run_identity"] == report["run_identity"]
                        and entry["baseline_run_identity"] == baseline["run_identity"]
                        and entry["history_run_identity"] == self.history_id("emissions", arm)
                        and entry["production"] == cell["production"] and entry["history_arm"] == arm,
                        f"Protection statistics uses a different inherited history or baseline: {entry['cell']}")
            members = self.member_table(directory / "member_retention_outcomes_all500.csv", ("cell",), cells,
                                        fields=("production", "history_arm"))
            for name, group in members.groupby("cell"):
                require((group.production == cells[name]["production"]).all()
                        and (group.history_arm == cells[name]["history_arm"]).all(),
                        f"Protection member rows use another baseline: {name}")
            self.product(directory / "source_annual_retention_all500.nc",
                         axes={"year": WINDOW_YEARS, "future_year": FUTURE_YEARS, "cell": list(cells),
                               "production": [cell["production"] for cell in cells.values()],
                               "history_arm": [cell["history_arm"] for cell in cells.values()]},
                         attrs={"plan_identity": plan["plan_identity"]})
        else:
            modes = {DEFAULT_MAINTENANCE: "11",
                     **{load: selector for selector, load in WOOD_MAINTENANCE_SENSITIVITIES.items()}}
            require(summary["temperature_alignment"]["calibration_window"] == [2013, 2022]
                    and summary["temperature_alignment"]["observed_warming_K"] == 1.15,
                    f"Incorrect maintenance temperature alignment: {directory}")
            values = self.member_table(
                directory / "member_contrasts.csv", ("scenario", "m"),
                ((s, m) for s in OVERSHOOT for m in modes),
                fields=("run_identity", "history_run_identity", "history_arm", "history_temperature_mean_K"))
            for m, selector in modes.items():
                arm = "H1" if selector == "11" else f"H1_{selector}"
                history_path = self.results / "historical_emissions" / arm
                parent = self.history_id("emissions", arm)
                history = summary["history_sources"][selector]
                require(history["arm"] == arm and history["identity"] == parent and history["wood_maintenance_load"] == m
                        and self.source_path(history["path"]) == history_path.resolve(),
                        f"Maintenance statistics uses a different {arm} history: {directory}")
                with xr.open_dataset(history_path / "annual_summary.nc", cache=False) as data:
                    sample = data.D_Tg.sel(year=slice(2013, 2022)).isel(config=[0, 499]).transpose("year", "config")
                    expected_mean = sample.values.astype(np.float64).mean(axis=0)
                for scenario in OVERSHOOT:
                    group = values[(values.scenario == scenario) & (values.m == m)]
                    if selector == "11":
                        report = self.future_report("emissions", scenario, arm)
                    else:
                        report = read_json(self.results / family / scenario / selector / "report.json")
                    require((group.run_identity == report["run_identity"]).all()
                            and (group.history_run_identity == parent).all() and (group.history_arm == arm).all(),
                            f"Stale maintenance source: {scenario}/{m}")
                    np.testing.assert_allclose(group.history_temperature_mean_K.iloc[[0, 499]], expected_mean,
                                               atol=1e-12, rtol=0.)

    def inspect(self):
        self.record("inputs", "prepared_ensemble", self.inputs,
                    lambda: self.product(self.inputs / "primary_parameters.nc"))
        for arm in SPINUP_ARMS:
            folder = self.results / "spinup" / arm
            self.record("spinup", arm, folder, lambda: self.spinup(folder, arm))
        for atmosphere in ATMOSPHERES:
            for arm in HISTORY_ARMS[atmosphere]:
                folder = self.results / f"historical_{atmosphere}" / arm
                self.record("history", f"{atmosphere}/{arm}", folder, lambda: self.history(folder, atmosphere, arm))
            for scenario in SCENARIOS:
                for arm in PRODUCTIONS:
                    folder = self.results / f"future_{atmosphere}" / scenario / arm
                    self.record("baseline_future", f"{atmosphere}/{scenario}/{arm}", folder,
                                lambda: self.baseline_future(folder, atmosphere, scenario, arm))
        evaluation = self.results / "evaluation_2020"
        self.record("evaluation", "emissions/H1/2020", evaluation, lambda: self.observation_2020(evaluation))
        for family, (_, levels) in FAMILY_CASES.items():
            folder = self.results / family
            self.record("family_manifest", family, folder, lambda: self.check_family(family, folder))
            for scenario in OVERSHOOT:
                for level, label in levels.items():
                    case = folder / scenario / label
                    name = level
                    if isinstance(level, tuple):
                        arm, cutoff = level
                        name = cutoff if arm == "H1" else f"{arm}/{cutoff}"
                    self.record(family, f"{scenario}/{name}", case, lambda: self.variant(family, scenario, level, case))
        local = self.results / "stand_experiments"
        self.record("local", "L1–L4 and L1 maintenance sensitivity", local, lambda: self.local(local))
        baseline = self.results / "own_history_analysis"
        self.record("statistics", "baseline", baseline, lambda: self.baseline_statistics(baseline))
        for family in ("birth_source_age_response", "land_supply_limited_young_retention", "wood_maintenance_sensitivity"):
            folder = self.results / family / "analysis"
            self.record("statistics", family, folder, lambda: self.variant_statistics(family, folder))

        totals = {}
        for group in dict.fromkeys(row["group"] for row in self.report_rows):
            totals[group] = dict(Counter(row["state"] for row in self.report_rows if row["group"] == group))
        active = self.monitor.get("active", {})
        monitor = dict(status=self.monitor.get("status"), phase=self.monitor.get("phase"),
                       active={key: dict(pid=row["pid"], live=active_process(row), log=row["log"])
                               for key, row in active.items()},
                       completed=self.monitor.get("completed", []), model_workers=self.monitor.get("model_workers"),
                       design=self.monitor.get("design"))
        return dict(status="complete" if all(row["state"] == "complete" for row in self.report_rows) else "incomplete",
                    code_commit=self.commit, historical_code_commit=self.historical_commit,
                    input_manifest_sha256=self.input_id, monitor=monitor,
                    totals=totals, cases=self.report_rows,
                    coverage="Declared fields and identities, full member and time coordinates, selected physical values")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT, help="Model checkout containing the simulated runs")
    parser.add_argument("--code-commit", help="Frozen model revision, defaulting to the matrix monitor revision")
    parser.add_argument("--historical-code-commit",
                        help="Code revision required for the published spin-ups and histories")
    args = parser.parse_args()
    try:
        result = Audit(args.input_root.resolve(), args.code_commit, args.historical_code_commit).inspect()
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        result = dict(status="incomplete", error=str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
