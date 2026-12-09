#!/usr/bin/env python3
"""Compare own-history CMIP7 futures on an observed present-day temperature anchor."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workflows.ensemble_statistics import plain, read_arm
from workflows.overshoot_phases import SCENARIOS, STAGES, STATES, describe, endpoints, stage_masks
from workflows.return_intervals import median_bounds, subtract_intervals, trajectory_endpoints

SCHEMA = "full-cmip7-own-history-age-response-aligned-v1"
HISTORY_YEARS = np.arange(2013, 2023)
YEARS = np.arange(2022, 2100)
OBSERVED_WARMING_K = 1.15
ARMS = {"reference": ("H0", "off"), "comparison": ("H1", "on")}
PAIR_METRICS = (
    "window_max_K", "window_max_year", "exceedance_years_77", "burden_77_Kyr",
    "T2099_K", "CO2_2099_ppm", "cumulative_net_PgC", "prepeak_net_PgC",
)


def ordered_ensemble(root):
    table = pd.read_csv(root / "inputs/ensemble/ordered_members.csv")
    if not np.array_equal(table.member_position, np.arange(500)) or table.source_config.nunique() != 500:
        raise ValueError("Expected the original ordered 500 member IDs")
    return table.source_config.to_list()


def read_history(root, ids, arm, production):
    path = root / "outputs/age_module/historical_emissions" / arm
    report = json.loads((path / "status.json").read_text())
    config = report["configuration"]
    if (report["status"] != "passed_historical" or report["source_config"] != ids
            or not config["emissions_driven"] or config["age_production"] != production):
        raise ValueError(f"Inconsistent emissions-driven history: {path}")
    return historical_anchors(path, ids, report["run_identity"])


def historical_anchors(path, ids, run_identity):
    with xr.open_dataset(path / "annual_summary.nc") as source:
        window = source.sel(year=slice(2013, 2022))
        if (window.source_config.values.tolist() != ids or not np.array_equal(window.year, HISTORY_YEARS)
                or source.attrs["run_identity"] != run_identity):
            raise ValueError(f"Incomplete or mismatched historical temperature support: {path}")
        temperature = window.D_Tg.transpose("year", "config").values.astype(np.float64)
        co2 = window.D_CO2.sel(year=2022).transpose("config").values
    if not np.isfinite(temperature).all():
        raise ValueError(f"History contains non-finite temperatures: {path}")
    return {"path": str(path), "identity": run_identity,
            "temperature": temperature, "mean": temperature.mean(axis=0), "co2_2022": co2}


def read_aligned_arm(path, ids, history):
    result = read_arm(path, ids, history["temperature"][-1], history["co2_2022"], np.zeros(len(ids)))
    if not all(np.isfinite(result[key]).all() for key in ("T", "CO2", "net", "NPP")):
        raise ValueError(f"Run contains incomplete physical trajectories: {path}")
    result["T_raw"] = result["T"]
    result["T"] = result["T_raw"] - history["mean"] + OBSERVED_WARMING_K
    return result


def read_future(root, ids, scenario, arm, production, history):
    path = root / "outputs/age_module/future_emissions" / scenario / arm
    report = json.loads((path / "status.json").read_text())
    config = report["configuration"]
    if (report["status"] != "passed_future" or report["members"] != len(ids)
            or config["scenario"] != scenario or config["arm"] != arm
            or config["atmosphere"] != "emissions" or config["age_production"] != production
            or config["end_year"] != 2099 or config["history_run_identity"] != history["identity"]):
        raise ValueError(f"Future does not continue the specified history: {path}")
    result = read_aligned_arm(path, ids, history)
    if result["run_identity"] != report["run_identity"]:
        raise ValueError(f"Future annual identity differs from its run report: {path}")
    result["path"] = str(path)
    guard = report["harvest_supply_guard"]
    result["drivers"] = {key: guard[key] for key in (
        "prepared_forcing_sha256", "prepared_requests_sha256", "capped_cells", "capped")}
    return result


def scenario_statistics(scenario, ids, futures):
    rows, phase_rows, return_bounds, duration_bounds = [], [], [], []
    for position, source_config in enumerate(ids):
        details, censored = {}, {}
        on = futures["comparison"]["T"][:, position]
        peak_index = np.flatnonzero(on == on.max())[-1]
        row = dict(scenario=scenario, member_position=position, source_config=source_config)
        for label, source in futures.items():
            t = source["T"][:, position]
            net = source["net"][:, position]
            endpoint = endpoints(t, YEARS)
            details[label] = endpoint
            censored[label] = trajectory_endpoints(YEARS, t)
            row.update({f"{label}_{key}": value for key, value in endpoint.items()})
            row.update({f"{label}_T2022_aligned_K": t[0], f"{label}_T2022_raw_K": source["T_raw"][0, position],
                        f"{label}_CO2_2099_ppm": source["CO2"][-1, position],
                        f"{label}_cumulative_net_PgC": net.sum(),
                        f"{label}_prepeak_net_PgC": net[:peak_index].sum()})
        comparison, reference = details["comparison"], details["reference"]
        for key in PAIR_METRICS:
            row[f"delta_{key}"] = row[f"comparison_{key}"] - row[f"reference_{key}"]
        row["lost_return_by_2099"] = reference["state"] == "exceeded_returned" and comparison["return_right_censored"]
        row["gained_return_by_2099"] = comparison["state"] == "exceeded_returned" and reference["return_right_censored"]
        row["delta_return_year_exact"] = comparison["return_year"] - reference["return_year"]
        row["both_resolved_overshoot_peaks"] = all(ep["resolved_overshoot_peak"] for ep in details.values())
        row["complete_comparison_cycle"] = False
        masks, supports = stage_masks(comparison, YEARS[1:])
        if all(mask.any() and support in ("observed_complete", "observed_to_window_end")
               for mask, support in zip(masks, supports)):
            row["complete_comparison_cycle"] = True
        for stage, mask, support in zip(STAGES, masks, supports):
            n = int(mask.sum())
            phase = dict(scenario=scenario, source_config=source_config, stage=stage,
                         stage_support=support, complete_cycle=row["complete_comparison_cycle"], years=n)
            for label, source in futures.items():
                phase[f"{label}_net_PgC"] = source["net"][mask, position].sum()
            phase["delta_net_PgC"] = phase["comparison_net_PgC"] - phase["reference_net_PgC"]
            phase["delta_net_PgC_yr"] = phase["delta_net_PgC"] / n if n else np.nan
            phase_rows.append(phase)
        if row["both_resolved_overshoot_peaks"]:
            for name, store in (("return_year", return_bounds), ("duration_years", duration_bounds)):
                a, b = (getattr(censored[arm], name) for arm in ("comparison", "reference"))
                delta = subtract_intervals(a, b)
                store.append(delta)
                row.update({f"delta_{name}_{key}": value for key, value in delta.as_dict().items()})
        rows.append(row)

    table, phases = pd.DataFrame(rows), pd.DataFrame(phase_rows)
    phase_cells = phases[phases.complete_cycle]
    states = {label: {state: int((table[f"{label}_state"] == state).sum()) for state in STATES} for label in ARMS}
    exact_n = states["reference"]["exceeded_returned"]
    lost_n = int(table.lost_return_by_2099.sum())
    return table, phases, dict(
        paired={key: describe(table[f"delta_{key}"]) for key in PAIR_METRICS},
        both_resolved_overshoot_peaks=int(table.both_resolved_overshoot_peaks.sum()),
        threshold_states=states,
        state_transitions={f"{ref}->{comp}": int(((table.reference_state == ref) & (table.comparison_state == comp)).sum())
                           for ref in STATES for comp in STATES},
        lost_returns=dict(count=lost_n, reference_returners=exact_n, fraction=lost_n / exact_n if exact_n else None),
        gained_returns=dict(count=int(table.gained_return_by_2099.sum()),
                            reference_still_above=states["reference"]["exceeded_still_above"]),
        return_delay_among_both_returned_years=describe(table.delta_return_year_exact),
        both_resolved_median_return_difference_bounds=interval_summary(return_bounds),
        both_resolved_median_peak_to_return_duration_difference_bounds=interval_summary(duration_bounds),
        phase_carbon_complete_cycles={
            stage: {key: describe(phase_cells.loc[phase_cells.stage == stage, key])
                    for key in ("years", "delta_net_PgC", "delta_net_PgC_yr")}
            for stage in STAGES},
    )


def interval_summary(values):
    bounds = median_bounds(values)
    return dict(n=len(values), median_bounds=None if bounds is None else bounds.as_dict())


def analyze(root, output):
    if output.exists():
        raise FileExistsError(f"Choose a new analysis directory: {output}")
    ids = ordered_ensemble(root)
    histories = {label: read_history(root, ids, *choice) for label, choice in ARMS.items()}
    sources, summaries, member_tables, phase_tables = {}, {}, [], []
    for scenario in SCENARIOS:
        futures = {label: read_future(root, ids, scenario, *choice, histories[label])
                   for label, choice in ARMS.items()}
        if futures["reference"]["drivers"] != futures["comparison"]["drivers"]:
            raise ValueError(f"Paired runs use different effective scenario drivers: {scenario}")
        members, phases, summaries[scenario] = scenario_statistics(scenario, ids, futures)
        sources[scenario] = futures
        member_tables.append(members)
        phase_tables.append(phases)

    dataset = xr.Dataset(coords=dict(scenario=list(SCENARIOS), arm=list(ARMS), year=YEARS,
                                     future_year=YEARS[1:], history_year=HISTORY_YEARS, config=np.arange(len(ids)),
                                     source_config=("config", ids)))
    for name, key, dimension in (
        ("temperature_raw_K", "T_raw", "year"), ("temperature_aligned_K", "T", "year"),
        ("CO2_anomaly_ppm", "CO2", "year"), ("net_land_uptake_PgC_yr", "net", "future_year"),
        ("NPP_PgC_yr", "NPP", "future_year"),
    ):
        data = np.stack([np.stack([sources[scenario][label][key] for label in ARMS]) for scenario in SCENARIOS])
        dataset[name] = (("scenario", "arm", dimension, "config"), data)
    dataset["history_temperature_raw_K"] = (
        ("arm", "history_year", "config"), np.stack([histories[label]["temperature"] for label in ARMS]))
    dataset["history_temperature_mean_K"] = (
        ("arm", "config"), np.stack([histories[label]["mean"] for label in ARMS]))
    dataset.attrs.update(schema=SCHEMA, temperature_alignment="T_raw - mean(T_raw, 2013–2022) + 1.15 K",
                         reference="H0 history and future", comparison="H1 history and future",
                         historical_support="Annual means; 2022 future window uses the annual historical temperature",
                         net_uptake="D_Fland - D_Eluc; positive into land, excludes permafrost")
    summary = dict(schema=SCHEMA, status="complete", created_utc=datetime.now(timezone.utc).isoformat(),
                   temperature_alignment=dict(for_each="member and arm", calibration_window=[2013, 2022],
                                              observed_warming_K=OBSERVED_WARMING_K, observed_baseline=[1850, 1900]),
                   windows=dict(maximum_and_return=[2022, 2099], exceedance_years_and_integrals=[2023, 2099]),
                   historical_sources={label: {k: source[k] for k in ("path", "identity")} for label, source in histories.items()},
                   future_sources={scenario: {label: {k: source[k] for k in ("path", "run_identity", "drivers")}
                                             for label, source in data.items()} for scenario, data in sources.items()},
                   source_config=ids, scenarios=summaries)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".analysis-", dir=output.parent) as temporary:
        pending = Path(temporary) / output.name
        pending.mkdir()
        dataset.to_netcdf(pending / "source_annual_paired_all500.nc", engine="netcdf4",
                          encoding={key: dict(zlib=True, complevel=2) for key in dataset.data_vars})
        pd.concat(member_tables, ignore_index=True).to_csv(pending / "paired_members_all500.csv", index=False)
        pd.concat(phase_tables, ignore_index=True).to_csv(pending / "member_stage_carbon_all500.csv", index=False)
        (pending / "summary.json").write_text(json.dumps(plain(summary), indent=2, allow_nan=False) + "\n")
        pending.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.input_root.resolve(), args.output.resolve())
