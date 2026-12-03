"""Check cohort routing and carbon conservation for a fully depleted stand."""

import os
import runpy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import xarray as xr


source = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(source))
fixture = runpy.run_path(str(source / 'tests/test_regional_forest_age.py'))['fixture']
from oscar._core._model._modules.regional_forest_age import total_carbon
if os.environ.get("OSCAR_FOREST_PHASE") == "historical":
    from depletion_events_historical import apply_annual_events
else:
    from depletion_events_future import apply_annual_events


layout, initial, pwood, phwp, weights = fixture()
layout = replace(layout, members=layout.members[:1])
initial = initial.isel(config=slice(0, 1))
oldest = layout.slots.index(('secdf', .5))
weights[:, (0, 3, 4)] = 0.
weights[:, (0, 3, 4), oldest] = 1.


def pair(initial, area):
    kwargs = (initial, layout, 10.5, np.array([area]), weights, pwood[:1], phwp[:1])
    retain, old = apply_annual_events(*kwargs, secondary_depletion_trial='retain')
    reset, new = apply_annual_events(*kwargs, secondary_depletion_trial='reset')
    xr.testing.assert_identical(old, new)
    xr.testing.assert_identical(retain.drop_vars('rf_A_forest'), reset.drop_vars('rf_A_forest'))
    np.testing.assert_allclose(total_carbon(initial), total_carbon(reset), rtol=0., atol=1e-12)
    return retain, reset, new


# Five Mha of the 30 Mha cohort leaves forest. Both harvest rows take the rest.
retain, reset, ledger = pair(initial, [5., 0., 0., 10., 15.])
np.testing.assert_allclose(retain.rf_A_forest.values.ravel(), [25., 10., 0.], atol=1e-12)
np.testing.assert_allclose(reset.rf_A_forest.values.ravel(), [0., 10., 25.], atol=1e-12)
np.testing.assert_allclose(ledger.secondary_depletion_area.sum(), 25., atol=1e-12)

# The remaining one Mha has live stocks, so the original cohort keeps its age.
retain, reset, ledger = pair(initial, [5., 0., 0., 10., 14.])
xr.testing.assert_identical(retain, reset)
assert float(ledger.secondary_depletion_area.sum()) == 0.

# An already empty donor stays old when the cut does not remove any W or F.
empty = initial.copy(deep=True)
empty.rf_W_forest.values[..., 0] = 0.
empty.rf_F_forest.values[..., 0] = 0.
retain, reset, ledger = pair(empty, [5., 0., 0., 10., 15.])
xr.testing.assert_identical(retain, reset)
assert float(ledger.secondary_depletion_area.sum()) == 0.
print(f'Event rule checks passed for {source.name}')
