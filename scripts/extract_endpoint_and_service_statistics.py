"""Extract year-end stocks, distributed establishment responses and wood delivery from paired trajectories."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from extract_cohort_responses import AGED_8, GE_40, ZONES, check_member_order, qstats


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def update_historical_2022(base: Path, source_configs: np.ndarray, staged: Path, out: Path) -> None:
    fields = {
        "forest_wood_carbon_PgC": ("rf_W_primary", "rf_W_forest"),
        "forest_fine_carbon_PgC": ("rf_F_primary", "rf_F_forest"),
        "nonforest_live_carbon_PgC": ("rf_C_nonforest",),
        "cwd_carbon_PgC": ("rf_C_cwd",),
        "soil_carbon_PgC": ("rf_C_soil",),
        "product_carbon_PgC": ("rf_C_hwp",),
    }

    def totals(state: xr.Dataset) -> dict[str, np.ndarray]:
        stocks = {}
        for name, variables in fields.items():
            stocks[name] = sum(
                state[var].sum([dim for dim in state[var].dims if dim != "config"], skipna=False).values
                for var in variables
            )
        return stocks

    with xr.open_dataset(base / "historical_emissions/H0/final_state.nc") as h0, \
         xr.open_dataset(base / "historical_emissions/H1/final_state.nc") as h1:
        check_member_order(source_configs, h0, h1)
        if int(h0.year) != 2022 or int(h1.year) != 2022:
            raise ValueError("Expected historical closing states at the end of 2022")
        off, on = totals(h0), totals(h1)
    delta = {name: on[name] - off[name] for name in fields}
    delta["live_carbon_PgC"] = (
        delta["forest_wood_carbon_PgC"] + delta["forest_fine_carbon_PgC"] + delta["nonforest_live_carbon_PgC"]
    )
    delta["land_carbon_PgC"] = (
        delta["live_carbon_PgC"] + delta["cwd_carbon_PgC"] + delta["soil_carbon_PgC"] + delta["product_carbon_PgC"]
    )
    if not np.isfinite(delta["land_carbon_PgC"]).all():
        raise ValueError("Nonfinite historical closing stocks")

    filename = "historical_endpoints.csv"
    columns, rows = read_csv(staged / filename)
    np.testing.assert_array_equal([int(row["source_config"]) for row in rows], np.arange(len(source_configs)))
    columns.extend(name for name in fields if name not in columns)
    for position, row in enumerate(rows):
        row.update({name: values[position] for name, values in delta.items()})
    write_csv(out / filename, columns, rows)


def update_distributed_curves(base: Path, source_configs: np.ndarray, staged: Path, out: Path) -> None:
    reg_stats = pd.read_csv(base / "evaluation_2020/regional_display_statistics.csv").set_index("region")
    weights = reg_stats["model_forest_area_Mha_median"]
    updates = {}
    with xr.open_dataset(base / "stand_experiments/fluxes_all500.nc") as ds:
        check_member_order(source_configs, ds)
        years = ds.relative_year.values
        regions = list(ds.reg_land.values.astype(str))
        arms = ds.sel(experiment=["L3", "L4"]).transpose("experiment", "config", "relative_year", "reg_land")
        production = arms["forest_production"].values
        cum_uptake = arms["cumulative_net_uptake"].values
    for group, group_regions in {**ZONES, "Global": regions}.items():
        idx = [regions.index(region) for region in group_regions]
        w = weights.loc[group_regions].to_numpy()
        w = w / w.sum()
        fp = (production[..., idx] * w).sum(axis=-1)
        cu = (cum_uptake[..., idx] * w).sum(axis=-1)
        off_production = fp[1]
        off_uptake = cu[1]
        for i, experiment in enumerate(("L3", "L4")):
            ratio = np.divide(fp[i], off_production, out=np.full_like(fp[i], np.nan), where=off_production > 0)
            for metric, paired in (
                ("g_ratio_vs_off", ratio),
                ("delta_cumulative_net_uptake_MgC_ha", cu[i] - off_uptake),
            ):
                for j, year in enumerate(years):
                    updates[experiment, group, int(year), metric] = qstats(paired[:, j])

    filename = "idealized_zone_and_global_curves.csv"
    columns, rows = read_csv(staged / filename)
    for row in rows:
        key = (row["experiment"], row["group"], int(row["relative_year"]), row["metric"])
        row.update(updates.pop(key, {}))
    if updates:
        raise ValueError("Missing distributed-establishment rows in the assembled curves")
    write_csv(out / filename, columns, rows)


def p1_area_changes(base: Path, scenario: str, source_configs: np.ndarray) -> dict[str, float]:
    p1 = base / f"p1_source_age_redistribution/{scenario}"
    h1 = base / f"future_emissions/{scenario}/H1"
    with xr.open_dataset(p1 / "detailed_age_annual.nc") as policy, \
         xr.open_dataset(h1 / "detailed_age_annual.nc") as baseline, \
         xr.open_dataset(p1 / "land_and_wood_services.nc") as services:
        check_member_order(source_configs, policy, baseline, services)
        forest_classes = set(policy.forest_class.values.astype(str))
        planting_events = []
        for label in services.event.values.astype(str):
            origin, destination = label.split("_to_")
            if origin not in forest_classes and destination in forest_classes:
                planting_events.append(label)
        planting_unmet = services["gross_conversion_unmet_Mha"].sel(event=planting_events).sum(["year", "reg_land", "event"])
        # Same 2099 duration-weighted area and forest age groups used for cancellation.
        p_area = policy["age_area_Mha"].sel(year=2099).sum("reg_land")
        b_area = baseline["age_area_Mha"].sel(year=2099).sum("reg_land")
        result = {"unmet_planting_Mha_med": float(np.median(planting_unmet.values))}
        for name, groups in (
            ("saved_forest_2099_Mha_med", [*AGED_8, "primary_unaged"]),
            ("saved_forest_ge40_2099_Mha_med", GE_40),
        ):
            selected = [p_area.sel(detailed_age_group=groups), b_area.sel(detailed_age_group=groups)]
            policy_total, baseline_total = (subset.sum("detailed_age_group").values for subset in selected)
            result[name] = float(np.median(policy_total - baseline_total))
    return result


def update_policy_summary(base: Path, source_configs: np.ndarray, staged: Path, out: Path) -> None:
    filename = "analysis/policy_summary.csv"
    columns, rows = read_csv(staged / filename)
    p1 = pd.read_csv(staged / "redistribution_members.csv", float_precision="round_trip")
    retention = pd.read_csv(staged / "retention_members.csv", float_precision="round_trip")

    columns.append("effect_Q_shortfall_PgC_med")
    columns.extend(f"wood_delivery_reduction_pct_of_baseline_{suffix}" for suffix in ("med", "q05", "q95"))
    for row in rows:
        scenario, arm = row["scenario"], row["arm"]
        if arm == "P1_under_10":
            members = p1.loc[p1["scenario"].eq(scenario)]
            requested = members["Q_requested_PgC"]
            shortfall = members["Q_shortfall_PgC"]
            row.update(p1_area_changes(base, scenario, source_configs))
        else:
            members = retention.loc[retention["cell"].eq(f"{scenario}_{arm}")]
            requested = members["policy_Q_requested_PgC"]
            shortfall = members["policy_Q_shortfall_PgC"]
        np.testing.assert_array_equal(members["source_config"], source_configs[members["member_position"]])
        np.testing.assert_array_equal(np.sort(members["member_position"]), np.arange(len(source_configs)))
        delta_delivered = members["effect_Q_achieved_PgC"]
        baseline_delivered = members["baseline_Q_achieved_PgC"]
        if not (requested.gt(0).all() and baseline_delivered.gt(0).all()):
            raise ValueError(f"Wood percentages require positive denominators for {scenario} {arm}")

        row["Q_requested_PgC"] = float(requested.median())
        row["Q_shortfall_PgC_med"] = float(shortfall.median())
        row["effect_Q_shortfall_PgC_med"] = float(members["effect_Q_shortfall_PgC"].median())
        for field, values in (
            ("Q_change_pct", 100.0 * delta_delivered / requested),
            ("wood_delivery_reduction_pct_of_baseline", -100.0 * delta_delivered / baseline_delivered),
        ):
            stats = qstats(values)
            for suffix, stat in (("med", "median"), ("q05", "q05"), ("q95", "q95")):
                row[f"{field}_{suffix}"] = stats[stat]

    write_csv(out / "policy_summary.csv", columns, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembled-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    recipe = Path(__file__).resolve().parents[1] / "source_data/reproduction.json"
    run = json.loads(recipe.read_text())["run"]
    base = Path(run["output_root"])
    source_configs = np.asarray(json.loads(Path(run["input_manifest"]).read_text())["source_config"], dtype=int)

    update_historical_2022(base, source_configs, args.assembled_dir, args.out_dir)
    update_distributed_curves(base, source_configs, args.assembled_dir, args.out_dir)
    update_policy_summary(base, source_configs, args.assembled_dir, args.out_dir)


if __name__ == "__main__":
    main()
