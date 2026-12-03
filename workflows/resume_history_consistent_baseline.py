#!/usr/bin/env python3
"""Finish interrupted baseline batches from their recorded original launch commands."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, "-B", *sys.argv])
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workflows.run_records import merge_stream, write_json
from workflows.run_regional_forest_age_batches import PRODUCTS as HISTORY_PRODUCTS, SPINUP_PRODUCTS
from workflows.run_regional_forest_age_batches import merge_member_datasets, merge_products

FUTURE_PRODUCTS = ("parameters.nc", "annual_summary.nc", "final_state.nc", "checkpoints/state_2099.nc")
DETAIL_PRODUCTS = ("detailed_age_native_steps.nc", "detailed_age_annual.nc")


def active_batches(output):
    targets = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isnumeric() or int(proc.name) == os.getpid():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            tokens = os.fsdecode((proc / "cmdline").read_bytes()).split("\0")
            if "--output" in tokens:
                path = Path(tokens[tokens.index("--output") + 1])
                if path.is_absolute() and path.is_relative_to(output):
                    targets.append(proc.name)
        except (FileNotFoundError, PermissionError, IndexError, ProcessLookupError):
            continue
    return targets


def read_report(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def completed_batch(directory, first, last, report, products, history):
    child = read_report(directory / "report.json")
    if report["configuration"].get("phase") == "spinup":
        expected = "passed_dynamic_spinup"
    else:
        expected = "passed_historical_batch" if history else "passed_future_batch"
    config = child.get("configuration", {})
    return (child.get("status") == expected and child.get("code_commit") == report["code_commit"]
            and (config.get("member_start"), config.get("member_stop")) == (first, last)
            and all((directory / name).is_file() for name in products))


def resume_worker(template, first, last, directory, attempts, report, products, history):
    if completed_batch(directory, first, last, report, products, history):
        return dict(batch=directory.name, exit_code=0, reused_complete=True)
    if directory.exists():
        directory.rename(attempts / directory.name)
    command = template.copy()
    for flag, value in (("--member-start", first), ("--member-stop", last), ("--output", directory)):
        command[command.index(flag) + 1] = str(value)
    log = attempts / f"{directory.name}.log"
    write_json(attempts / f"{directory.name}.command.json", command)
    environment = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    with log.open("w") as stream:
        run = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    if run.returncode or not completed_batch(directory, first, last, report, products, history):
        raise RuntimeError(f"Resumed batch did not complete: {log}")
    return dict(batch=directory.name, exit_code=0, reused_complete=False)


def publish_future(output, chunks, reference, report):
    records, config = [], report["configuration"]
    for first, last, directory in chunks:
        child = read_report(directory / "report.json")
        settings = child["configuration"]
        for key in ("scenario", "arm", "atmosphere", "tau_years", "age_production", "history_policy",
                    "harvest_contract", "end_year", "history_run_identity"):
            if settings[key] != config[key]:
                raise ValueError(f"Batch setting differs from the arm report: {directory}, {key}")
        for key in ("organ_production_identity", "detailed_age", "arithmetic_join", "wood_maintenance_load"):
            if settings.get(key) != config.get(key):
                raise ValueError(f"Batch setting differs from the arm report: {directory}, {key}")
        records.append(dict(directory=str(directory), run_identity=child["run_identity"],
                            member_start=first, member_stop=last, elapsed_seconds=child["elapsed_seconds"]))
    (output / "checkpoints").mkdir(exist_ok=True)
    for product in FUTURE_PRODUCTS:
        arrays = [xr.load_dataset(directory / product) for _, _, directory in chunks]
        try:
            for ds, child in zip(arrays, records):
                if ds.attrs["run_identity"] != child["run_identity"]:
                    raise ValueError(f"Batch product differs from its run identity: {product}, {child['directory']}")
                if product == "annual_summary.nc" and not np.array_equal(ds.year, np.arange(2022, 2100)):
                    raise ValueError(f"Missing annual continuation support: {child['directory']}")
                if product in ("final_state.nc", "checkpoints/state_2099.nc") and int(ds.year) != 2099:
                    raise ValueError(f"Final continuation checkpoint has the wrong year: {child['directory']}")
            merged = merge_member_datasets(arrays, reference, report["run_identity"], member_geometry=False)
            merged.attrs.update(history_policy=config["history_policy"], scenario=config["scenario"], arm=config["arm"],
                                harvest_contract=config["harvest_contract"])
            merged.to_netcdf(output / product)
        finally:
            for ds in arrays:
                ds.close()
    report["batches"] = records
    if config.get("detailed_age"):
        ids = reference.source_config.values.tolist()
        for product in DETAIL_PRODUCTS:
            merge_stream([directory / product for _, _, directory in chunks], output / product, ids,
                         dict(scientific_run_identity=report["run_identity"], original_member_count=500))
        write_json(output / "detailed_age_diagnostics.json",
                   dict(status="complete", members=500, native_steps=154, scientific_run_identity=report["run_identity"],
                        products=list(DETAIL_PRODUCTS), role="Observed during the formal integration"))


def resume(output, jobs):
    output = output.resolve()
    if not output.is_relative_to(ROOT / "outputs/age_module"):
        raise ValueError("Select an execution inside the current isolated study tree")
    report = read_report(output / "status.json")
    if report.get("status") in ("passed_dynamic_spinup", "passed_historical", "passed_future"):
        print(json.dumps(dict(status="already_complete", output=str(output))))
        return
    config = report["configuration"]
    spinup = config.get("phase") == "spinup"
    history = "emissions_driven" in config
    logs = ROOT / ".runtime/baseline_logs" / output.relative_to(ROOT / "outputs/age_module")
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = active_batches(output)
        if active:
            raise RuntimeError(f"Workers are still active: {', '.join(active)}")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if report["code_commit"] != commit:
            raise ValueError("Resume from the original code commit recorded for this arm")
        command_file = next(iter(sorted((output / "launch").glob("*.command.json"))), None)
        if command_file is None:
            raise RuntimeError(f"No recorded batch command is available: {output}")
        template = json.loads(command_file.read_text())
        expected_worker = "run_regional_forest_age.py" if history else "run_regional_forest_age_future.py"
        if str(ROOT / "workflows" / expected_worker) not in template:
            raise ValueError(f"Batch command belongs to a different worktree: {command_file}")
        batch_size = int(config["batch_size"])
        chunks = [(first, min(first + batch_size, 500),
                   output / "batches" / f"{first:03d}_{min(first + batch_size, 500):03d}")
                  for first in range(0, 500, batch_size)]
        products = SPINUP_PRODUCTS if spinup else HISTORY_PRODUCTS if history else FUTURE_PRODUCTS
        if not history and config.get("detailed_age"):
            products += DETAIL_PRODUCTS
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        attempts = output / "launch" / f"resumed-{stamp}"
        attempts.mkdir()
        report.update(status="resuming", resumed_at_utc=stamp, completed_batches=[])
        report.pop("error", None)
        write_json(output / "status.json", report)
        try:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                tasks = [pool.submit(resume_worker, template, *chunk, attempts, report, products, history)
                         for chunk in chunks]
                for done in as_completed(tasks):
                    report["completed_batches"].append(done.result())
                    write_json(output / "status.json", report)
            from workflows.run_regional_forest_age_future import INPUTS
            reference_file = INPUTS / "primary_parameters.nc"
            with xr.open_dataset(reference_file) as reference:
                if history:
                    merge_products(output, chunks, reference, report)
                else:
                    publish_future(output, chunks, reference, report)
            status = "passed_dynamic_spinup" if spinup else "passed_historical" if history else "passed_future"
            report.update(status=status, resume_completed_at_utc=stamp)
            write_json(output / "report.json", report)
            write_json(output / "status.json", report)
            print(json.dumps(dict(status=report["status"], output=str(output), batches=len(chunks))))
        except Exception as error:
            report.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(output / "status.json", report)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, required=True)
    arguments = parser.parse_args()
    if arguments.jobs < 1:
        parser.error("--jobs must be positive")
    resume(arguments.output, arguments.jobs)
