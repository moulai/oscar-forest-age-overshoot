#!/usr/bin/env python3
"""Record the passed historical parents and matched future inputs for dependent runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workflows.analyze_history_consistent_age_response import ARMS, SCENARIOS, ordered_ensemble
from workflows.run_records import digest, identity, now, write_json
from workflows.prepare_regional_forest_age_inputs import (
    COHORT_RENEWAL_INPUTS, COHORT_RENEWAL_SCHEMA, cohort_renewal_manifest, cohort_wood_maintenance,
)

SCHEMA = "matched-cmip7-own-history-sources-v2"
DESTINATION = ROOT / "outputs/age_module/own_history_sources/PLAN.json"
SOLVER = dict(nt=2, dtype="float64", scheme="imex", adapt_nt=False, worker_batch_size=10)


def prepare(root, output):
    ids = ordered_ensemble(root)
    inputs = root / COHORT_RENEWAL_INPUTS.relative_to(ROOT)
    manifest = cohort_renewal_manifest(inputs)
    if manifest is None:
        raise ValueError("The natural-wood input bundle is required")
    inputs_id = digest(inputs / "manifest.json")
    maintenance = cohort_wood_maintenance(manifest)
    histories = {}
    for label, (arm, production) in ARMS.items():
        folder = root / "outputs/age_module/historical_emissions" / arm
        report = json.loads((folder / "status.json").read_text())
        config = report["configuration"]
        if (report["status"] != "passed_historical" or report["source_config"] != ids
                or config["age_production"] != production or not config["emissions_driven"]
                or config.get("production_model") != COHORT_RENEWAL_SCHEMA
                or config.get("wood_maintenance_load") != maintenance
                or report["input_manifest"]["sha256"] != inputs_id):
            raise ValueError(f"Invalid inherited history for {label}: {folder}")
        histories[label] = dict(path=str(folder), run_identity=report["run_identity"], arm=arm,
                                code_commit=report["code_commit"], configuration=report["configuration"],
                                organ_production=report.get("organ_production"))
    cells = []
    for scenario in SCENARIOS:
        arms = {}
        for label, (arm, production) in ARMS.items():
            folder = root / "outputs/age_module/future_emissions" / scenario / arm
            report = json.loads((folder / "status.json").read_text())
            config = report["configuration"]
            if (report["status"] != "passed_future" or report["members"] != 500
                    or config["scenario"] != scenario or config["arm"] != arm or config["age_production"] != production
                    or config["end_year"] != 2099 or config["atmosphere"] != "emissions"
                    or config.get("production_model") != COHORT_RENEWAL_SCHEMA
                    or config.get("wood_maintenance_load") != maintenance
                    or config["history_run_identity"] != histories[label]["run_identity"]):
                raise ValueError(f"Invalid continuation for {label}: {folder}")
            with xr.open_dataset(folder / "annual_summary.nc") as annual:
                if annual.source_config.values.tolist() != ids or annual.attrs["run_identity"] != report["run_identity"]:
                    raise ValueError(f"Past run report differs from its published member output: {folder}")
            arms[label] = (folder, report)

        def drivers(report):
            guard = report["harvest_supply_guard"]
            return {key: guard[key] for key in ("prepared_forcing_sha256", "prepared_requests_sha256", "capped")}

        off, on = (arms[label][1] for label in ("reference", "comparison"))
        if drivers(on) != drivers(off):
            raise ValueError(f"Paired continuation sources differ for {scenario}")
        guard = on["harvest_supply_guard"]
        forcing = guard["working_copy"] or guard["prepared_forcing"]
        cells.append(dict(scenario=scenario,
                          comparison_on=str(arms["comparison"][0]), comparison_on_identity=on["run_identity"],
                          reference_off=str(arms["reference"][0]), reference_off_identity=off["run_identity"],
                          forcing=forcing, forcing_sha256=digest(forcing) if guard["working_copy"] else guard["prepared_forcing_sha256"],
                          requests=guard["prepared_requests"], requests_sha256=guard["prepared_requests_sha256"],
                          inherited_land_driver_treatment="Common prepared requests and recorded secondary land supply handling",
                          capped_cells=guard["capped_cells"]))
    plan = dict(schema=SCHEMA, production_model=COHORT_RENEWAL_SCHEMA, input_manifest_sha256=inputs_id,
                source_config=ids, ordered_source_ids_sha256=identity(ids), scenarios=list(SCENARIOS),
                histories=histories, cells=cells, solver=SOLVER, anchor_year=2022, end_year=2099)
    plan["plan_identity"] = identity(plan)
    if output.exists():
        if json.loads(output.read_text())["plan_identity"] != plan["plan_identity"]:
            raise FileExistsError(f"Existing source plan has a different identity: {output}")
        return
    plan["prepared_at_utc"] = now()
    write_json(output, plan)
    print(json.dumps(dict(status="complete", source_plan=str(output), plan_identity=plan["plan_identity"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    prepare(args.input_root.resolve(), args.output.resolve())
