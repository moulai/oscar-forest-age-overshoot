"""Record run identities and merge NetCDF member batches."""

from __future__ import annotations

from datetime import datetime, timezone

import hashlib

import json

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()

def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)

def local(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("All sources and outputs must remain inside the study")
    return str(path.relative_to(ROOT))

def merge_stream(paths, output, ids, attrs):
    """Concatenate original config slices without loading full cohort states."""
    from netCDF4 import Dataset
    with Dataset(paths[0]) as template, Dataset(output, "w", format="NETCDF4") as destination:
        for name, dim in template.dimensions.items():
            destination.createDimension(name, 500 if name == "config" else len(dim))
        destination.setncatts({**{k: template.getncattr(k) for k in template.ncattrs()}, **attrs})
        for name, variable in template.variables.items():
            options = {}
            if "_FillValue" in variable.ncattrs():
                options["fill_value"] = variable.getncattr("_FillValue")
            if variable.dtype is not str and np.dtype(variable.dtype).kind not in ("O", "S", "U"):
                options.update(zlib=True, complevel=2)
            target = destination.createVariable(name, variable.datatype, variable.dimensions, **options)
            target.setncatts({k: variable.getncattr(k) for k in variable.ncattrs() if k != "_FillValue"})
        position = 0
        for path in paths:
            with Dataset(path) as chunk:
                count = len(chunk.dimensions["config"])
                if chunk.variables["source_config"][:].tolist() != ids[position:position + count]:
                    raise RuntimeError("Batch identity/order changed during publication")
                for name, variable in chunk.variables.items():
                    target = destination.variables[name]
                    if "config" in variable.dimensions:
                        index = [slice(None)] * variable.ndim
                        index[variable.dimensions.index("config")] = slice(position, position + count)
                        target[tuple(index)] = variable[:]
                    elif position == 0:
                        target[...] = variable[...]
                    elif not np.array_equal(target[...], variable[...], equal_nan=np.dtype(variable.dtype).kind in ("f", "c") if variable.dtype is not str else False):
                        raise RuntimeError("A non-member coordinate/quantity changed between batches: " + name)
                position += count
        if position != 500:
            raise RuntimeError("An arm did not assemble all original 500")
