"""Extract source tables through SSH from a completed simulation checkout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import tarfile
import tempfile

from rebuild_source_data import RECIPE, PROJECT


REMOTE_EXTRACT = """\
set -euo pipefail
cd -- "$1"
staging=$(mktemp -d -- "$2/.source-data.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
tar -C "$staging" -xf -
HDF5_USE_FILE_LOCKING=FALSE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$3" -B "$staging/scripts/rebuild_source_data.py" --out-dir "$staging/rebuilt" >&2
tar -C "$staging/rebuilt" -cf - .
"""


def unpack_source_tables(archive: Path, directory: Path, expected: set[str]) -> None:
    seen = set()
    with tarfile.open(archive) as source:
        for entry in source:
            if entry.isdir():
                continue
            name = PurePosixPath(entry.name).as_posix()
            if not entry.isfile() or name not in expected or name in seen:
                raise ValueError(f"Unexpected entry in the source data archive: {entry.name}")
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(entry) as data, target.open("wb") as output:
                shutil.copyfileobj(data, output)
            seen.add(name)
    if missing := expected - seen:
        raise ValueError(f"Missing source data files: {', '.join(sorted(missing))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="New local directory for the extracted tables")
    parser.add_argument("--ssh-target", required=True, help="SSH account or configured host alias")
    parser.add_argument("--server-study", required=True, help="Absolute path to the server study")
    parser.add_argument("--server-scratch", help="Existing writable absolute directory, defaulting to the remote checkout")
    parser.add_argument("--remote-python", default=".venv-model/bin/python",
                        help="Python interpreter relative to the remote checkout or an absolute path")
    args = parser.parse_args()

    destination = args.out_dir.absolute()
    if destination.exists() or destination.is_symlink() or not destination.parent.is_dir():
        parser.error("--out-dir must be a new directory with an existing parent")
    study = PurePosixPath(args.server_study)
    scratch = PurePosixPath(args.server_scratch) if args.server_scratch else study
    if not study.is_absolute() or not scratch.is_absolute():
        parser.error("server paths must be absolute")
    connect = ["ssh", "-T", "--", args.ssh_target]
    remote_command = shlex.join(["bash", "-c", REMOTE_EXTRACT, "source-data",
                                 str(study), str(scratch), args.remote_python])

    recipe = json.loads(RECIPE.read_text())
    inputs = {"source_data/reproduction.json", "scripts/rebuild_source_data.py"}
    inputs.update(f"source_data/{name}" for name in recipe["retained_inputs_sha256"])
    inputs.update(stage["script"] for stage in recipe["stages"])
    outputs = {"reproduction.json", *recipe["retained_inputs_sha256"]}
    outputs.update(name for stage in recipe["stages"] for name in stage["tables"])

    with tempfile.TemporaryDirectory(prefix=".remote-source-data-", dir=destination.parent) as temp:
        staging = Path(temp)
        bundle = staging / "input.tar"
        received = staging / "source_data.tar"
        with tarfile.open(bundle, "w") as archive:
            for name in sorted(inputs):
                archive.add(PROJECT / name, arcname=name)
        with bundle.open("rb") as input_stream, received.open("wb") as output_stream:
            subprocess.run([*connect, remote_command], stdin=input_stream, stdout=output_stream, check=True)
        unpack_source_tables(received, staging / "tables", outputs)
        (staging / "tables").rename(destination)
    print(destination)


if __name__ == "__main__":
    main()
