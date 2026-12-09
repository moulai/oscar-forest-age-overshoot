"""Select the historical forest kernels in spin-up and history workers."""
from os import environ
from pathlib import Path

if environ.get("OSCAR_FOREST_PHASE") == "historical":
    __path__.insert(0, str(Path(__file__).with_name("historical")))
