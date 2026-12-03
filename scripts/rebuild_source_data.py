"""Extract the source tables from a completed, audited matrix."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
RECIPE = PROJECT / "source_data/reproduction.json"


def verified_bytes(path: Path, expected_sha256: str) -> bytes:
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 differs from the input inventory for {path}")
    return contents


def read_accepted_member_ids(run: dict, member_count: int) -> list[int]:
    manifest_path = Path(run["input_manifest"])
    raw_manifest = manifest_path.read_bytes()
    input_digest = hashlib.sha256(raw_manifest).hexdigest()
    if input_digest not in (run["input_manifest_sha256"], run["trajectory_input_manifest_sha256"]):
        raise ValueError("Input manifest differs from both the distributed inputs and the trajectory inputs")
    member_ids = json.loads(raw_manifest)["source_config"]
    if len(member_ids) != member_count or len(set(member_ids)) != member_count:
        raise ValueError(f"Expected {member_count} distinct original member IDs")

    root = Path(run["output_root"])
    audit = json.loads((root / "verification/audit.json").read_text())
    status = json.loads((root / "verification/status.json").read_text())
    for record in (audit, status):
        if record["status"] != "complete" or record["input_manifest_sha256"] != input_digest:
            raise ValueError("The model audit and matrix must be complete for the same inputs")
    if (audit["code_commit"] != status["code_commit"] or
            audit["historical_code_commit"] != status.get("historical_code_commit", status["code_commit"])):
        raise ValueError("The model revisions differ between the audit and matrix records")

    plan = json.loads((root / "own_history_sources/PLAN.json").read_text())
    content = {k: v for k, v in plan.items() if k not in ("plan_identity", "prepared_at_utc")}
    expected = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    if plan["plan_identity"] != expected or plan["source_config"] != member_ids:
        raise ValueError("The future plan has inconsistent inputs or member order")
    for parent in plan["histories"].values():
        if parent["code_commit"] != audit["historical_code_commit"]:
            raise ValueError("The future plan uses another historical revision")
    verified_bytes(Path(run["forest_latitude_mask"]), run["forest_latitude_mask_sha256"])
    return member_ids


def standardize_member_ids(path: Path, previous_id: str, member_ids: list[int]) -> None:
    positions = {member_id: position for position, member_id in enumerate(member_ids)}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = reader.fieldnames
    columns.insert(columns.index("source_config"), "member_position")
    for row in rows:
        value = int(row["source_config"])
        position = value if previous_id == "member_position" else positions[value]
        if not 0 <= position < len(member_ids):
            raise ValueError(f"Invalid member position {position} in {path}")
        row["member_position"] = position
        row["source_config"] = member_ids[position]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_member_table(path: Path, spec: dict, member_ids: list[int]) -> None:
    observed: dict[tuple[str, ...], set[int]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            position = int(row["member_position"])
            member_id = int(row["source_config"])
            if not 0 <= position < len(member_ids) or member_ids[position] != member_id:
                raise ValueError(f"Unexpected member pair ({position}, {member_id}) in {path}")
            if "ordered_source_config" in row and int(row["ordered_source_config"]) != member_id:
                raise ValueError(f"Conflicting original IDs for member {position} in {path}")
            group = tuple(row[field] for field in spec["group_by"])
            seen = observed.setdefault(group, set())
            if position in seen:
                raise ValueError(f"Repeated member position {position} for {group} in {path}")
            seen.add(position)
    if set(observed) != {tuple(group) for group in spec["groups"]}:
        raise ValueError(f"Unexpected groups in {path}: {sorted(observed)}")
    for group, seen in observed.items():
        if len(seen) != len(member_ids):
            raise ValueError(f"Expected {len(member_ids)} members for {group} in {path}, got {len(seen)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for the assembled source tables")
    args = parser.parse_args()
    destination = args.out_dir.resolve()
    if destination.exists() or not destination.parent.is_dir():
        parser.error("--out-dir must be a new directory with an existing parent")

    recipe = json.loads(RECIPE.read_text())
    identity = recipe["member_identity"]
    member_ids = read_accepted_member_ids(recipe["run"], identity["member_count"])
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=destination.parent) as tmp:
        staging = Path(tmp)
        assembled = staging / "source_data"
        (assembled / "analysis").mkdir(parents=True)
        for filename, digest in recipe["retained_inputs_sha256"].items():
            (assembled / filename).write_bytes(verified_bytes(RECIPE.parent / filename, digest))

        for index, step in enumerate(recipe["stages"], 1):
            script = PROJECT / step["script"]
            extracted = staging / f"stage-{index}"
            print(f"Extracting {script.name}", flush=True)
            command = [sys.executable, "-B", str(script), "--out-dir", str(extracted)]
            if step.get("assembled_inputs"):
                command.extend(["--assembled-dir", str(assembled)])
            subprocess.run(command, check=True)
            for filename in step["tables"]:
                target = assembled / filename
                shutil.copyfile(extracted / target.name, target)

        for filename, spec in identity["tables"].items():
            path = assembled / filename
            if "raw_source_config_is" in spec:
                standardize_member_ids(path, spec["raw_source_config_is"], member_ids)
            validate_member_table(path, spec, member_ids)
        shutil.copyfile(RECIPE, assembled / RECIPE.name)
        assembled.rename(destination)
    print(f"Source data rebuilt in {destination}")


if __name__ == "__main__":
    main()
