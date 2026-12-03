#!/usr/bin/env python3
"""Complete the matched Cancel and Shift experiments at four age thresholds."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from workflows import run_land_supply_limited_young_retention as cancel
from workflows import run_p1_source_age_redistribution as shift
from workflows import run_regional_forest_age_future as future
from workflows.run_records import digest, identity, local, now, write_json
from workflows.merge_member_batches import merge_batch_chunks as merge_stream

FORMAL = ROOT / "outputs/age_module"
OUT = FORMAL / "management_thresholds"
CANCEL = OUT / "cancel"
SCENARIOS = ("VL", "LN")
CANCEL_CUTOFFS = (10, 20, 30)
SHIFT_CUTOFFS = (20, 30, 40)


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def plan_at(path):
    plan = read(path)
    content = {k: v for k, v in plan.items() if k not in ("plan_identity", "prepared_at_utc")}
    check(identity(content) == plan["plan_identity"], f"Inconsistent plan {path}")
    return plan


def save_plan(directory, plan, **updates):
    content = {k: v for k, v in plan.items() if k not in ("plan_identity", "prepared_at_utc")}
    content.update(updates)
    content["plan_identity"] = identity(content)
    path = directory / "PLAN.json"
    if path.exists():
        check(plan_at(path)["plan_identity"] == content["plan_identity"], f"Different plan at {path}")
    else:
        content["prepared_at_utc"] = now()
        write_json(path, content)
    return path


def prepare():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "oscar", "workflows", "management"],
                   cwd=ROOT, check=True)
    source = plan_at(FORMAL / "own_history_sources/PLAN.json")
    former_cancel = plan_at(FORMAL / "land_supply_limited_young_retention/PLAN.json")
    former_shift = plan_at(FORMAL / "p1_source_age_redistribution/PLAN.json")
    ids = source["source_config"]
    check(len(ids) == len(set(ids)) == 500, "Expected the original ordered 500")
    check(former_cancel["source_config"] == former_shift["source_config"] == ids, "Formal plan IDs differ")
    check(former_cancel["source_versions"] == cancel.versions(), "Cancel workflow differs from the formal plan")
    check(former_cancel["base_plan_identity"] == former_shift["parent_plan_identity"] == source["plan_identity"],
          "Management plans use a different baseline plan")
    check(former_shift["cutoff_years"] == 10, "The formal Shift template must use ten years")
    template = {}
    for role, arm, mode in (("reference", "H0", "off"), ("comparison", "H1", "on")):
        parent = source["histories"][role]
        history = read(ROOT / parent["path"] / "report.json")
        check(history["status"] == "passed_historical" and history["run_identity"] == parent["run_identity"]
              and history["source_config"] == ids and history["configuration"]["wood_maintenance_load"] == 0.32,
              f"Inconsistent formal history for {arm}")
        for scenario in SCENARIOS:
            case = next(c for c in source["cells"] if c["scenario"] == scenario)
            for name in ("forcing", "requests"):
                check(digest(ROOT / case[name]) == case[f"{name}_sha256"], f"Changed {scenario} {name}")
            key = f"{role}_{mode}"
            baseline = read(ROOT / case[key] / "report.json")
            check(baseline["status"] == "passed_future" and baseline["members"] == 500
                  and baseline["run_identity"] == case[f"{key}_identity"]
                  and baseline["configuration"]["history_run_identity"] == history["run_identity"],
                  f"Inconsistent formal baseline for {scenario} {arm}")
            if arm == "H0":
                old = next(c for c in former_cancel["cells"]
                           if c["scenario"] == scenario and c["history_arm"] == arm and c["cutoff_years"] == 40)
                check(old["baseline_run_identity"] == baseline["run_identity"], "Cancel baseline differs")
                template[scenario] = old
            else:
                old = read(FORMAL / "p1_source_age_redistribution" / scenario / "report.json")
                check(old["status"] == "passed_p1_redistribution" and old["members"] == 500
                      and old["plan_identity"] == former_shift["plan_identity"]
                      and old["history_run_identity"] == history["run_identity"], "Shift template identity differs")
    provenance = dict(model_code_commit=commit,
                      supplement_workflow_sha256=digest(Path(__file__)))
    cells = []
    for scenario, old in template.items():
        for n in CANCEL_CUTOFFS:
            name = f"protect_under_{n}"
            cells.append(dict(old, cell=f"{scenario}_H0_{name}", cutoff_years=n,
                              output=local(CANCEL / scenario / "H0" / name)))
    cancel_plan = save_plan(CANCEL, former_cancel, cells=cells, output_root=local(CANCEL),
                            planned_new_scientific_configurations=6,
                            formal_policy_plan_identity=former_cancel["plan_identity"], **provenance)
    shift_plans = []
    for n in SHIFT_CUTOFFS:
        directory = OUT / f"shift_{n}"
        cells = [dict(c, baseline=c["comparison_on"], baseline_run_identity=c["comparison_on_identity"],
                      history_arm="H1", production="on", wood_maintenance_load=0.32, cutoff_years=n,
                      output=local(directory / c["scenario"])) for c in former_shift["cells"]]
        shift_plans.append(save_plan(
            directory, former_shift, cells=cells, cutoff_years=n, anchor_year=2022, end_year=2099,
            members_per_cell=500, output_root=local(directory),
            formal_policy_plan_identity=former_shift["plan_identity"],
            design=f"Keep the original clearance and standing-harvest requests and exclude secondary cohorts younger than {n} years",
            area_feasibility="For each region and year, prorate strict secondary clearances only when the eligible opening stock is insufficient. Nonforest activities sharing an opening source are prorated when their combined request exceeds that stock. A 32-epsilon fractional margin at saturation prevents negative parcel areas from arithmetic roundoff. The original requests remain in the service ledger.",
            **({"area_roundoff_limit_Mha": 1e-10} if n in (30, 40) else {}),
            **provenance))
    return [cancel_plan, *shift_plans]


def run_identity(plan, cell):
    if plan["schema"] == cancel.SCHEMA:
        return identity(dict(plan_identity=plan["plan_identity"], cell=cell["cell"]))
    return identity(dict(plan=plan["plan_identity"], scenario=cell["scenario"]))


def fit_area_requests(request, rows, capacity):
    """Prorate only requests above their shared opening area capacity."""
    requested = request[:, rows].sum(axis=1)
    # The allocator divides by the sum of eligible area, allocates each row
    # and subtracts the resulting parcel sums. Leave enough float64 headroom
    # for these reductions only at saturation.
    usable = capacity * (1. - 32. * np.finfo(np.float64).eps)
    fraction = np.minimum(1., np.divide(usable, requested, out=np.ones_like(capacity), where=requested > 0))
    request[:, rows] *= fraction[:, None]


def enable_shift_area_capacity(layout, cutoff):
    """Bound infeasible area allocations before the existing Shift event solver."""
    from oscar._core._model._modules import regional_forest_age_native as native

    original = native.apply_secondary_agb_request_events
    clear_rows = [i for i, event in enumerate(layout.events) if event.source_class == "secdf"
                  and event.kind == "conversion" and event.vegetation_action == "clear"]
    other_secondary = [i for i, event in enumerate(layout.events) if event.source_class == "secdf"
                       and event.kind == "conversion" and event.vegetation_action != "clear"]
    nonforest_rows = {source: [i for i, event in enumerate(layout.events) if event.source_class == source]
                      for source in layout.nonforest_classes}
    births = np.asarray(layout.births)

    def capped(state, member_layout, time, event_area, *args, **kwargs):
        request = np.array(event_area, dtype=float, copy=True)
        if np.any(request[:, other_secondary]):
            raise ValueError("Shift capacity routing requires only clearance conversions from secondary forest")
        eligible = (time - births) >= cutoff
        area = state.rf_A_forest.sel(forest_class="secdf").values[0]
        fit_area_requests(request, clear_rows, area[:, eligible].sum(axis=1))
        opening = state.rf_A_nonforest.transpose("config", "reg_land", "nonforest_class")
        for source, rows in nonforest_rows.items():
            fit_area_requests(request, rows, opening.sel(nonforest_class=source).values[0])
        return original(state, member_layout, time, request, *args, **kwargs)

    native.apply_secondary_agb_request_events = capped
    return native, original


def run_shift_worker(plan, label, first, output):
    """Apply the recorded bounded-area correction for the 30- and 40-year rules."""
    from oscar._core._model._modules import regional_forest_age as land

    limit = plan.get("area_roundoff_limit_Mha")
    if limit is None:
        shift.worker(plan, label, first, output)
        return {}

    original = land.select_joint_block
    correction = {"negative_cells": 0, "maximum_abs_Mha": 0.0}

    def select_nonnegative(area, weights, demands, **kwargs):
        minimum = float(np.min(area, initial=0.0))
        if minimum < 0.0:
            check(minimum >= -limit, f"Temporary area {minimum:.16g} Mha exceeds the roundoff allowance")
            correction["negative_cells"] += int(np.count_nonzero(area < 0.0))
            correction["maximum_abs_Mha"] = max(correction["maximum_abs_Mha"], -minimum)
            area = np.maximum(area, 0.0)
        return original(area, weights, demands, **kwargs)

    try:
        land.select_joint_block = select_nonnegative
        shift.worker(plan, label, first, output)
    finally:
        land.select_joint_block = original
    return {"temporary_area_roundoff": correction}


def worker(path, label, first, output):
    plan = plan_at(path)
    if plan["schema"] == cancel.SCHEMA:
        cancel.PROTECTION = (("H0", "reference", "off", CANCEL_CUTOFFS),)
        cancel.worker(SimpleNamespace(plan=path, cell=label, member_start=first,
                                      member_stop=first + 10, batch_output=output))
        return

    shift.CUTOFF = plan["cutoff_years"]
    from workflows.run_regional_forest_age import diagnostics

    integrate = shift.integrate
    audit = {}

    def integrate_and_check(state, parameters, forcing, layout, kernels, preference):
        module, original = enable_shift_area_capacity(layout, plan["cutoff_years"])
        try:
            annual, final, native, detailed = integrate(
                state, parameters, forcing, layout, kernels, preference, keep_anchor=True)
        finally:
            module.apply_secondary_agb_request_events = original
        audit["diagnostics"] = diagnostics(state, final, annual)
        audit["solved_atmosphere"] = future.assert_solved_atmosphere(annual, forcing)
        return annual.sel(year=slice(2023, 2099)), final, native, detailed

    shift.integrate = integrate_and_check
    audit.update(run_shift_worker(plan, label, first, output))
    report = dict(read(output / "status.json"), **audit)
    write_json(output / "report.json", future.plain(report))


def batch_path(path, cell, first):
    name = cell.get("cell", cell["scenario"])
    return path.parent / "batches" / name / f"{first:03d}_{first + 10:03d}"


def complete_batch(path, plan, cell, first):
    if not (path / "report.json").is_file():
        return False
    report = read(path / "report.json")
    parent = cell.get("history_run_identity", plan.get("history_run_identity"))
    return (report["status"] == "complete"
            and report["run_identity"] == run_identity(plan, cell)
            and report["history_run_identity"] == parent
            and report["source_config"] == plan["source_config"][first:first+10]
            and "diagnostics" in report
            and ("area_roundoff_limit_Mha" not in plan or "temporary_area_roundoff" in report))


def launch(path, plan, cell, first):
    batch = batch_path(path, cell, first)
    if complete_batch(batch, plan, cell, first):
        return
    name = cell.get("cell", cell["scenario"])
    if batch.exists():
        batch.rename(batch.with_name(batch.name + ".attempt-" + now().replace(":", "")))
    logs = path.parent / "logs"
    logs.mkdir(exist_ok=True)
    log = logs / f"{name}_{first:03d}_{now().replace(':', '')}.log"
    command = [sys.executable, "-u", "-B", __file__, "--worker", str(path), name, str(first), str(batch)]
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    check(result.returncode == 0 and complete_batch(batch, plan, cell, first), f"Failed worker: {log}")


def publish(path, plan, cell):
    batches = [batch_path(path, cell, first) for first in range(0, 500, 10)]
    check(all(complete_batch(b, plan, cell, first) for b, first in zip(batches, range(0, 500, 10))),
          f"Missing original batches for {cell['output']}")
    if plan["schema"] == cancel.SCHEMA:
        cancel.publish((plan, cell, path.parent / "batches"))
        return

    target = ROOT / cell["output"]
    with TemporaryDirectory(prefix=".publishing-", dir=path.parent) as temporary:
        pending = Path(temporary) / target.name
        pending.mkdir()
        rid = run_identity(plan, cell)
        for product in shift.PRODUCTS:
            merge_stream([b / product for b in batches], pending / product,
                         plan["source_config"], dict(run_identity=rid, original_member_count=500))
        report = dict(status="passed_p1_redistribution", schema=plan["schema"], members=500,
                      source_config=plan["source_config"], plan_identity=plan["plan_identity"],
                      run_identity=rid, history_run_identity=plan["history_run_identity"], configuration=cell,
                      solver=plan["solver"], batches=[read(b / "report.json") for b in batches],
                      completed_at_utc=now())
        write_json(pending / "report.json", report)
        pending.rename(target)
    shutil.rmtree(batches[0].parent)


def run(jobs):
    with (OUT / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = prepare()
        cases = [(p, plan, c) for p in paths if (plan := plan_at(p)) for c in plan["cells"]]
        active = []
        published = []
        for path, plan, cell in cases:
            target = ROOT / cell["output"]
            if target.exists():
                report = read(target / "report.json")
                check(report["members"] == 500 and report["run_identity"] == run_identity(plan, cell),
                      f"Different existing result: {target}")
                published.append(cell["output"])
            else:
                active.append((path, plan, cell))
        receipt = OUT / "execution_manifest.json"
        state = dict(status="running", jobs=jobs, started_at_utc=now(), pid=os.getpid(),
                     plan_identities={local(p): plan_at(p)["plan_identity"] for p in paths},
                     completed_batches=len(published)*50, published_cells=published)

        def update(**fields):
            state.update(heartbeat_at_utc=now(), **fields)
            write_json(receipt, state)

        try:
            update()
            pending_cases = {p: [] for p in paths}
            for case in active:
                pending_cases[case[0]].append(case)
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                pilots = {pool.submit(launch, *case, 0): case[0] for case in active}
                pending = dict(pilots)
                waiting = {p: len(cases) for p, cases in pending_cases.items()}
                failed = {}
                while pending:
                    done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                    for job in done:
                        path = pending.pop(job)
                        if job.cancelled():
                            continue
                        try:
                            job.result()
                        except Exception as error:
                            failed[str(path)] = f"{type(error).__name__}: {error}"
                            for queued, other in pending.items():
                                if other == path:
                                    queued.cancel()
                        else:
                            state["completed_batches"] += 1
                            if job in pilots:
                                waiting[path] -= 1
                                if waiting[path] == 0 and str(path) not in failed:
                                    pending.update({
                                        pool.submit(launch, *case, first): path
                                        for first in range(10, 500, 10) for case in pending_cases[path]
                                    })
                    update(failed_plans=failed)
            update(status="publishing")
            for path, plan, cell in active:
                if str(path) in failed:
                    continue
                print("Publishing", cell["output"], flush=True)
                publish(path, plan, cell)
                published.append(cell["output"])
                update()
            check(not failed, f"Run plans with failed workers: {failed}")
            update(status="complete", completed_at_utc=now())
        except BaseException as error:
            update(status="failed", error=f"{type(error).__name__}: {error}")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare", action="store_true")
    phase.add_argument("--jobs", type=int, choices=range(1, 251), metavar="N")
    phase.add_argument("--worker", nargs=4, metavar=("PLAN", "CELL", "FIRST", "OUTPUT"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    check(not OUT.is_symlink(), f"Expected a local output directory at {OUT}")
    if args.worker:
        path, label, first, output = args.worker
        worker(Path(path), label, int(first), Path(output))
    elif args.prepare:
        for path in prepare():
            print(local(path), plan_at(path)["plan_identity"])
    else:
        run(args.jobs)


if __name__ == "__main__":
    main()
