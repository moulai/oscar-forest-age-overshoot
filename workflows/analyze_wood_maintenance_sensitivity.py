"""Compare whole-history wood-maintenance arms with the matched default H1."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workflows.ensemble_statistics import YEARS, describe, plain
from workflows.analyze_history_consistent_age_response import (
    HISTORY_YEARS, OBSERVED_WARMING_K, historical_anchors, read_aligned_arm,
)
from workflows.run_birth_source_age_response import MAINTENANCE, SCENARIOS, SENSITIVITY_SCHEMA
from workflows.run_records import write_json


def completed_arm(path, history, ids, plan_identity, status, report=None):
    if report is None:
        report = json.loads((path / "report.json").read_text())
    if (report.get("status") != status or report.get("members") != len(ids)
            or report.get("plan_identity") != plan_identity
            or report.get("history_run_identity") != history["identity"]):
        raise ValueError(f"Incomplete or incompatible sensitivity parent: {path}")
    arm = read_aligned_arm(path, ids, history)
    if arm["run_identity"] != report["run_identity"]:
        raise ValueError(f"Published annual trajectory does not match its report: {path}")
    return arm


def load_history(parent, ids, arm, maintenance):
    path = ROOT / parent["path"]
    report = json.loads((path / "report.json").read_text())
    cfg = report["configuration"]
    if (parent["arm"] != arm or report["status"] != "passed_historical"
            or report["source_config"] != ids or report["run_identity"] != parent["run_identity"]
            or not cfg["emissions_driven"] or cfg["age_production"] != "on"
            or cfg["wood_maintenance_load"] != maintenance):
        raise ValueError(f"Expected the matching age-on emissions history: {path}")
    return historical_anchors(path, ids, parent["run_identity"])


def analyze(plan_path, output):
    plan = json.loads(plan_path.read_text())
    ids = plan["source_config"]
    modes = {"11": .32, **MAINTENANCE}
    arms = {"11": "H1", **{selector: f"H1_{selector}" for selector in MAINTENANCE}}
    cells = {(cell["scenario"], cell["selector"]): cell for cell in plan["cells"]}
    if (plan["schema"] != SENSITIVITY_SCHEMA or plan.get("birth_source_cutoff") is not None
            or len(ids) != 500 or len(set(ids)) != 500
            or set(cells) != {(scenario, selector) for scenario in SCENARIOS for selector in MAINTENANCE}
            or len(cells) != len(plan["cells"])
            or sorted(baseline["scenario"] for baseline in plan["baselines"]) != sorted(SCENARIOS)):
        raise ValueError("Expected the six all-cohort maintenance futures with the original member order")
    history_roles = {"11": "comparison", **{selector: selector for selector in MAINTENANCE}}
    histories = {selector: load_history(plan["histories"][role], ids, arms[selector], modes[selector])
                 for selector, role in history_roles.items()}
    frames = []
    for baseline in plan["baselines"]:
        scenario = baseline["scenario"]
        path = ROOT / baseline["paths"]["11"]
        default_history = histories["11"]
        report = json.loads((path / "report.json").read_text())
        cfg = report["configuration"]
        if (report["status"] != "passed_future" or report["members"] != len(ids)
                or report["run_identity"] != baseline["run_identities"]["11"]
                or (cfg["scenario"], cfg["arm"], cfg["atmosphere"], cfg["wood_maintenance_load"],
                    cfg["history_run_identity"]) != (scenario, "H1", "emissions", modes["11"], default_history["identity"])):
            raise ValueError("Default maintenance must reuse the completed matched H1 future")
        normal = read_aligned_arm(path, ids, default_history)
        if normal["run_identity"] != report["run_identity"]:
            raise ValueError(f"Default annual trajectory differs from its report: {path}")
        # Use a common calendar for time-matched statistics, including tied peaks.
        peak = YEARS[::-1][np.argmax(normal["T"][::-1], axis=0)]
        prepeak = YEARS[1:, None] <= peak
        for selector, maintenance in modes.items():
            history = histories[selector]
            if selector == "11":
                tested = normal
            else:
                cell = cells[scenario, selector]
                output_dir = ROOT / cell["output"]
                cell_report = json.loads((output_dir / "report.json").read_text())
                expected = (selector, arms[selector], Path(history["path"]).resolve(), history["identity"], maintenance)
                declared = (cell["history_role"], cell["history_arm"], (ROOT / cell["history_directory"]).resolve(),
                            cell["history_run_identity"], cell["wood_maintenance_load"])
                published = (cell_report["selector"], cell_report["history_arm"],
                             (ROOT / cell_report["history_directory"]).resolve(),
                             cell_report["history_run_identity"], cell_report["wood_maintenance_load"])
                if declared != expected or published != expected or cell_report["source"] != cell:
                    raise ValueError(f"Maintenance future does not use its own matched history: {output_dir}")
                tested = completed_arm(output_dir, history, ids,
                                       plan["plan_identity"], "passed_wood_maintenance_sensitivity", report=cell_report)
            frame = pd.DataFrame(dict(scenario=scenario, source_config=ids, m=maintenance,
                                      run_identity=tested["run_identity"], reference_peak_year=peak,
                                      history_arm=arms[selector], history_run_identity=history["identity"],
                                      history_temperature_mean_K=history["mean"]))
            delta_t = tested["T"] - normal["T"]
            delta_net = tested["net"] - normal["net"]
            frame["peak_K_vs_default"] = tested["T"].max(axis=0) - normal["T"].max(axis=0)
            frame["temperature_at_reference_peak_K_vs_default"] = delta_t[peak - YEARS[0], np.arange(len(ids))]
            frame["net_to_reference_peak_PgC_vs_default"] = (delta_net * prepeak).sum(axis=0)
            frame["net_2023_2099_PgC_vs_default"] = delta_net.sum(axis=0)
            frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output / "member_contrasts.csv", index=False)
    metrics = [name for name in data if "_vs_" in name]
    summary = {scenario: {str(m): {name: describe(group[name]) for name in metrics}
                          for m, group in scenario_data.groupby("m")}
               for scenario, scenario_data in data.groupby("scenario")}
    sources = {selector: dict(path=history["path"], identity=history["identity"],
                              arm=arms[selector], wood_maintenance_load=modes[selector])
               for selector, history in histories.items()}
    write_json(output / "summary.json", plain(dict(
        status="complete", schema=SENSITIVITY_SCHEMA, plan_identity=plan["plan_identity"],
        history_run_identity=histories["11"]["identity"], history_sources=sources,
        temperature_alignment=dict(for_each="member and arm", calibration_window=HISTORY_YEARS[[0, -1]].tolist(),
                                   observed_warming_K=OBSERVED_WARMING_K),
        reference_peak="Last maximum of the default H1 in 2022–2099 for each member and pathway",
        members_per_condition=len(ids), metrics=summary)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    analyze(args.plan, args.output)
