"""Extract annual land use from the VL and LN emissions-driven H1 trajectories."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def extract(root: Path, scenario: str) -> pd.DataFrame:
    with xr.open_dataset(root / scenario / "H1/detailed_age_annual.nc") as data:
        np.testing.assert_array_equal(data.year, np.arange(2023, 2100))
        stand_ages = ["0_to_5", "5_to_10", "10_to_20", "20_to_30", "30_to_40",
                      "40_to_60", "60_to_100", "100_plus"]
        planted = data.true_birth_area_Mha.sel(birth_source="nonforest_establishment").sum("reg_land")
        cleared = data.event_source_age_area_Mha.sel(
            event_process="conversion_clear", detailed_age_group=stand_ages
        ).sum(["reg_land", "detailed_age_group"])
        young = data.age_area_Mha.sel(detailed_age_group=stand_ages[:2]).sum(["reg_land", "detailed_age_group"])
        return pd.DataFrame({
            "scenario": scenario, "year": data.year.values,
            "gross_planting_Mha_yr": planted.median("config").values,
            "gross_clearing_Mha_yr": cleared.median("config").values,
            "net_forest_change_Mha_yr": (planted - cleared).median("config").values,
            "young_0_9_area_Mha": young.median("config").values,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    root = Path("outputs/age_module/future_emissions")
    table = pd.concat([extract(root, scenario) for scenario in ("VL", "LN")], ignore_index=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_dir / "annual_forest_land_use.csv", index=False)


if __name__ == "__main__":
    main()
