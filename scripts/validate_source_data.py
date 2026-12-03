"""Check the published source tables against the ordered joint parameter ensemble."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from rebuild_source_data import RECIPE, validate_member_table


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    recipe = json.loads(RECIPE.read_text())
    manifest = json.loads((root / recipe["run"]["input_manifest"]).read_text())
    with (root / "inputs/ensemble/ordered_members.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    members = [int(row["source_config"]) for row in rows]
    if members != manifest["source_config"] or len(set(members)) != 500:
        raise ValueError("The ordered input IDs do not match the 500-member ensemble")
    np.testing.assert_array_equal([int(row["member_position"]) for row in rows], np.arange(len(members)))
    with xr.open_dataset(root / "inputs/ensemble/OSCARv4_Par_RCMIP3.nc") as ensemble:
        np.testing.assert_array_equal(ensemble.config, members)
    for name, spec in recipe["member_identity"]["tables"].items():
        validate_member_table(RECIPE.parent / name, spec, members)

    root = RECIPE.parent / "management"
    policy_keys = ["scenario", "policy", "production", "cutoff_years"]
    policy = pd.read_csv(root / "paired_members.csv.gz", usecols=[*policy_keys, "member_position", "source_config"])
    interactions = pd.read_csv(root / "cancel_interaction_members.csv.gz",
                               usecols=["scenario", "cutoff_years", "member_position", "source_config"])
    expected_policies = {(pathway, rule, arm, cutoff)
                         for pathway in ("VL", "LN") for cutoff in (10, 20, 30, 40)
                         for rule, arm in (("Cancel", "H0"), ("Cancel", "H1"), ("Shift", "H1"))}
    expected_interactions = {(pathway, cutoff) for pathway in ("VL", "LN") for cutoff in (10, 20, 30, 40)}
    for data, keys, expected in ((policy, policy_keys, expected_policies),
                                 (interactions, ["scenario", "cutoff_years"], expected_interactions)):
        groups = data.groupby(keys)
        if set(groups.groups) != expected:
            raise ValueError(f"Unexpected combinations of {keys}")
        for _, group in groups:
            np.testing.assert_array_equal(group.member_position, np.arange(len(members)))
            np.testing.assert_array_equal(group.source_config, members)
    print("Verified the joint ensemble, six source tables, 24 management contrasts and eight interactions.")


if __name__ == "__main__":
    main()
