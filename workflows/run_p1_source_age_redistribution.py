#!/usr/bin/env python3
"""Protect secondary stands under age ten while retaining land and harvest requests."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workflows.main_age_process_support import strict_young_weights
from workflows.prepare_own_history_sources import DESTINATION, SCHEMA as BASE_SCHEMA
from workflows.netcdf_diagnostics import netcdf
from workflows.run_records import identity, merge_stream, now, write_json
from workflows.integrate_cohorts import integrate, load_batch

OUT = ROOT / "outputs/age_module/p1_source_age_redistribution"
SCHEMA = "matched-cmip7-p1-own-history-source-age-redistribution-v1"
SCENARIOS = ("VL", "LN")
CUTOFF = 10
PRODUCTS = ("annual_summary.nc", "final_state.nc", "parameters.nc",
            "detailed_age_annual.nc", "detailed_age_native_steps.nc", "land_and_wood_services.nc")


def prepare():
    sources = json.loads(DESTINATION.read_text())
    if sources.get("schema") != BASE_SCHEMA:
        raise ValueError("The completed own-history source plan is required")
    parent = sources["histories"]["comparison"]
    cells = [cell for cell in sources["cells"] if cell["scenario"] in SCENARIOS]
    plan = dict(schema=SCHEMA, parent_plan_identity=sources["plan_identity"], cells=cells, cutoff_years=CUTOFF,
                source_config=sources["source_config"], history_directory=parent["path"],
                history_run_identity=parent["run_identity"], histories=sources["histories"], solver=sources["solver"],
                design="For each regional event retain the original request and exclude secondary forests younger than ten")
    plan["plan_identity"] = identity(plan)
    path = OUT / "PLAN.json"
    if path.exists() and json.loads(path.read_text())["plan_identity"] != plan["plan_identity"]:
        raise FileExistsError(f"An existing P1 plan has a different identity: {path}")
    write_json(path, plan)
    return plan


def services(annual, detailed, forcing, layout):
    conversion_events = [event.event_id for event in layout.events if event.kind == "conversion"]
    selected = detailed.event_selected_area_Mha.sel(event=conversion_events)
    requested = forcing.event_area.sel(year=annual.year, event=conversion_events)
    requested, selected = xr.broadcast(requested, selected)
    result = xr.Dataset(dict(
        gross_conversion_requested_Mha=requested,
        gross_conversion_executed_Mha=selected,
        gross_conversion_unmet_Mha=(requested - selected).clip(min=0),
        secondary_wood_requested_PgC=annual.rf_sec_agb_request,
        secondary_wood_delivered_PgC=annual.rf_sec_agb_achieved,
        secondary_wood_unmet_PgC=annual.rf_sec_agb_shortfall,
        secondary_harvest_footprint_Mha=annual.rf_sec_agb_area,
    ))
    result.attrs.update(scope="Native annual gross conversion and secondary standing-harvest accounts",
                        interpretation="Q is above-ground harvested carbon. Requests and realized services are reported separately.")
    return result


def worker(plan, scenario, first, out):
    cell = next(cell for cell in plan["cells"] if cell["scenario"] == scenario)
    out.mkdir(parents=True, exist_ok=False)
    selection = slice(first, first + 10)
    ids = plan["source_config"][selection]
    run_identity = identity(dict(plan=plan["plan_identity"], scenario=scenario))
    report = dict(status="running", scenario=scenario, plan_identity=plan["plan_identity"],
                  run_identity=run_identity, source_config=ids, history_run_identity=plan["history_run_identity"],
                  started_at_utc=now())
    write_json(out / "status.json", report)
    try:
        state, parameters, forcing, layout, kernels = load_batch(plan, cell, selection, age_on=True)
        annual, final, native, detailed = integrate(
            state, parameters, forcing, layout, kernels, strict_young_weights(layout, CUTOFF))
        if int(final.year) != 2099 or annual.year.values.tolist() != list(range(2023, 2100)):
            raise ValueError("The protected trajectory did not reach the complete 2099 horizon")
        accounts = services(annual, detailed, forcing, layout)
        products = (annual, final, parameters, detailed, native, accounts)
        for dataset, filename in zip(products, PRODUCTS):
            dataset.attrs.update(run_identity=run_identity, plan_identity=plan["plan_identity"],
                                 history_run_identity=plan["history_run_identity"])
            netcdf(dataset, out / filename)
        report.update(status="complete", members=10, completed_at_utc=now())
        write_json(out / "status.json", report)
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(out / "status.json", report)
        raise


def run(plan, jobs, pilot_only):
    stage = OUT / "batches" / plan["plan_identity"][:16]
    stage.mkdir(parents=True, exist_ok=True)
    logs = stage / "logs"
    logs.mkdir(exist_ok=True)

    def submit(scenario, first):
        batch = stage / scenario / f"{first:03d}_{first + 10:03d}"
        if batch.exists():
            path = batch / "status.json"
            status = json.loads(path.read_text()) if path.is_file() else {}
            if (status.get("status") == "complete" and status.get("plan_identity") == plan["plan_identity"]
                    and status.get("source_config") == plan["source_config"][first:first + 10]):
                return batch
            if status.get("plan_identity") not in (None, plan["plan_identity"]):
                raise ValueError(f"Existing batch uses a different plan: {batch}")
            failed = batch.with_name(batch.name + ".attempt-" + now().replace(":", ""))
            batch.rename(failed)
        log = logs / f"{scenario}_{first:03d}.{now().replace(':', '')}.log"
        command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "--worker",
                   "--scenario", scenario, "--member-start", str(first), "--batch-output", str(batch)]
        environment = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Coupled P1 batch failed: {log}")
        return batch

    receipt = dict(schema=SCHEMA, plan_identity=plan["plan_identity"], status="running",
                   pilot_only=pilot_only, started_at_utc=now(), completed_batches=[])
    path = OUT / "execution_manifest.json"
    with (OUT / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(path, receipt)
        try:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                pilots = [pool.submit(submit, scenario, 0) for scenario in SCENARIOS]
                for run in as_completed(pilots):
                    receipt["completed_batches"].append(str(run.result()))
                    write_json(path, receipt)
                if not pilot_only:
                    active = [pool.submit(submit, scenario, first)
                              for scenario in SCENARIOS for first in range(10, 500, 10)]
                    for run in as_completed(active):
                        receipt["completed_batches"].append(str(run.result()))
                        write_json(path, receipt)
            if not pilot_only:
                for scenario in SCENARIOS:
                    target = OUT / scenario
                    if target.exists():
                        report = json.loads((target / "report.json").read_text())
                        if report["plan_identity"] != plan["plan_identity"] or report["status"] != "passed_p1_redistribution":
                            raise RuntimeError(f"Invalid existing P1 result: {target}")
                        continue
                    directories = [stage / scenario / f"{i:03d}_{i + 10:03d}" for i in range(0, 500, 10)]
                    with TemporaryDirectory(prefix=".p1-publish-", dir=OUT) as temporary:
                        pending = Path(temporary) / scenario
                        pending.mkdir()
                        run_identity = identity(dict(plan=plan["plan_identity"], scenario=scenario))
                        for name in PRODUCTS:
                            merge_stream([directory / name for directory in directories], pending / name,
                                         plan["source_config"], dict(run_identity=run_identity, original_member_count=500))
                        report = dict(status="passed_p1_redistribution", members=500,
                                      plan_identity=plan["plan_identity"], run_identity=run_identity,
                                      history_run_identity=plan["history_run_identity"], completed_at_utc=now())
                        write_json(pending / "report.json", report)
                        pending.rename(target)
            receipt.update(status="pilot_complete" if pilot_only else "complete", completed_at_utc=now())
            write_json(path, receipt)
        except Exception as error:
            receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(path, receipt)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare", action="store_true")
    phase.add_argument("--pilot", action="store_true")
    phase.add_argument("--run", action="store_true")
    phase.add_argument("--worker", action="store_true")
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--member-start", type=int)
    parser.add_argument("--batch-output", type=Path)
    parser.add_argument("--jobs", type=int, default=50)
    args = parser.parse_args()
    if args.worker:
        if args.scenario is None or args.member_start not in range(0, 500, 10) or args.batch_output is None:
            parser.error("Select one scenario and an original consecutive ten-member batch")
        worker(json.loads((OUT / "PLAN.json").read_text()), args.scenario, args.member_start, args.batch_output)
    else:
        plan = prepare()
        if args.prepare:
            print(json.dumps(dict(status="prepared", plan_identity=plan["plan_identity"], scenarios=list(SCENARIOS))))
        else:
            run(plan, args.jobs, args.pilot)
