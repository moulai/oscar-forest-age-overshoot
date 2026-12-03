"""Primary harvest and natural stand replacement on native forest cohorts."""
from dataclasses import replace

import numpy as np
import xarray as xr

from oscar._core._model._modules.dead_carbon import DeadCarbonRates
from oscar._core._model._modules.land_geometry import EventSpec, LandClass
from oscar._core._model._modules.regional_forest_age import (
    RegionalLayout, RegionalRates, advance_carbon, apply_annual_events, total_carbon,
)
from oscar._core._model._modules.regional_forest_age_diagnostics import harvest_source_summary
from oscar._core._model._modules.regional_forest_booked_renewal import split_loss_area
from oscar._core._model._modules.self_coupled_age_production import ActiveAgeProduction


def renewal_layout(members=('m',)):
    classes = (LandClass('primf', 'Forest', 'forest_unaged'),
               LandClass('secdf', 'Forest', 'forest_cohort'),
               LandClass('pasture', 'Pasture', 'nonforest'))
    events = (
        EventSpec('primf_harv', 'primf', 'secdf', 'harvest', 'clear', 'reset', 'proportional'),
        EventSpec('deforestation', 'primf', 'pasture', 'conversion', 'clear', 'none', 'proportional'),
        EventSpec('reforestation', 'pasture', 'secdf', 'conversion', 'retain', 'reset', 'proportional', 'source_p_wood'),
    )
    return RegionalLayout(('R',), members, classes, (0.5, 8.5, 10.5),
                          ('Forest', 'Pasture'), ('short',), events,
                          age_primary=True, renewal_fraction=0.07)


def test_primary_harvest_uses_all_remaining_ages_and_their_actual_carbon():
    layout = renewal_layout()
    opening = layout.empty_state(10.5)
    opening.rf_A_primary.values[:] = 10.
    opening.rf_W_primary.values[:] = 1.
    opening.rf_F_primary.values[:] = 0.2
    opening.rf_A_forest.loc[dict(forest_class='primf')] = [15., 5., 0.]
    opening.rf_W_forest.loc[dict(forest_class='primf')] = [0.9, 0.1, 0.]
    opening.rf_F_forest.loc[dict(forest_class='primf')] = [0.3, 0.1, 0.]
    opening.rf_A_nonforest.values[:] = 12.
    opening.rf_C_nonforest.values[:] = 0.24
    weights = np.zeros((1, len(layout.events), len(layout.slots)))
    old_slot = layout.slots.index(('primf', 0.5))
    new_slot = layout.slots.index(('primf', 8.5))
    weights[0, 0, [0, old_slot, new_slot]] = [1., 2., 3.]
    weights[0, 1, old_slot] = 1.
    weights[0, 2, layout.slots.index(('pasture', None))] = 1.
    final, ledger = apply_annual_events(opening, layout, 10.5, [[12., 6., 2.]], weights,
                                        [[[0.8, 0.25]]], [[[[0.4], [0.4]]]])
    # Conversion reserves 6 Mha from the old slot. The 12 Mha cut takes half
    # of the remaining [10, 9, 5] Mha. It reaches each donor's actual W and F.
    np.testing.assert_allclose(ledger.selected_area.values[0, 0, [0, old_slot, new_slot]], [5., 4.5, 2.5])
    np.testing.assert_allclose(ledger.removed_wood.sel(event='primf_harv'), 0.82)
    np.testing.assert_allclose(ledger.removed_other.sel(event='primf_harv'), 0.24)
    np.testing.assert_allclose(final.rf_A_primary, 5.)
    np.testing.assert_allclose(final.rf_A_forest.values[0, 0, -1], [4.5, 2.5, 0.])
    newborn = dict(forest_class='secdf', birth_time=10.5)
    np.testing.assert_allclose(final.rf_A_forest.sel(newborn), 14.)
    # Only the 2 Mha retained establishment contributes the donor's live carbon.
    np.testing.assert_allclose(final.rf_W_forest.sel(newborn), 0.01)
    np.testing.assert_allclose(final.rf_F_forest.sel(newborn), 0.03)
    np.testing.assert_allclose(total_carbon(final), total_carbon(opening))
    age = harvest_source_summary(ledger, layout).rf_harvest_area_by_age.squeeze()
    np.testing.assert_allclose(age.values, [2.5, 4.5, 0., 5., 0.])


def test_primary_harvest_oldest_first_clears_unaged_then_oldest_cohorts():
    import pytest

    events = tuple(
        replace(ev, selection="oldest") if ev.event_id == "primf_harv" else ev
        for ev in renewal_layout().events
    )
    layout = replace(renewal_layout(), events=events)
    opening = layout.empty_state(10.5)
    opening.rf_A_primary.values[:] = 10.
    opening.rf_W_primary.values[:] = 1.
    opening.rf_F_primary.values[:] = 0.2
    opening.rf_A_forest.loc[dict(forest_class="primf")] = [15., 5., 0.]
    opening.rf_W_forest.loc[dict(forest_class="primf")] = [0.9, 0.1, 0.]
    opening.rf_F_forest.loc[dict(forest_class="primf")] = [0.3, 0.1, 0.]
    opening.rf_A_nonforest.values[:] = 12.
    opening.rf_C_nonforest.values[:] = 0.24
    weights = np.zeros((1, len(layout.events), len(layout.slots)))
    old_slot = layout.slots.index(("primf", 0.5))
    new_slot = layout.slots.index(("primf", 8.5))
    weights[0, 0, [0, old_slot, new_slot]] = [1., 2., 3.]
    weights[0, 1, old_slot] = 1.
    weights[0, 2, layout.slots.index(("pasture", None))] = 1.

    # After 6 Mha conversion from slot 0.5, remaining primf is [unaged=10, 0.5=9, 8.5=5].
    # 12 Mha oldest-first cut exhausts all 10 Mha unaged first, then takes 2 Mha of slot 0.5.
    final, ledger = apply_annual_events(opening, layout, 10.5, [[12., 6., 2.]], weights,
                                        [[[0.8, 0.25]]], [[[[0.4], [0.4]]]])
    np.testing.assert_allclose(ledger.selected_area.values[0, 0, [0, old_slot, new_slot]], [10., 2., 0.])
    np.testing.assert_allclose(ledger.removed_wood.sel(event="primf_harv"), 1. + (2. / 15.) * 0.9)
    np.testing.assert_allclose(ledger.removed_other.sel(event="primf_harv"), 0.2 + (2. / 15.) * 0.3)
    np.testing.assert_allclose(final.rf_A_primary, 0.)
    np.testing.assert_allclose(final.rf_A_forest.values[0, 0, -1], [7., 5., 0.])
    np.testing.assert_allclose(total_carbon(final), total_carbon(opening))
    age = harvest_source_summary(ledger, layout).rf_harvest_area_by_age.squeeze()
    np.testing.assert_allclose(age.values, [0., 2., 0., 10., 0.])

    # 21 Mha oldest-first cut spans unaged (10), slot 0.5 (all 9 remaining), and 2 Mha of slot 8.5.
    final_deep, ledger_deep = apply_annual_events(opening, layout, 10.5, [[21., 6., 2.]], weights,
                                                  [[[0.8, 0.25]]], [[[[0.4], [0.4]]]])
    np.testing.assert_allclose(ledger_deep.selected_area.values[0, 0, [0, old_slot, new_slot]], [10., 9., 2.])
    np.testing.assert_allclose(final_deep.rf_A_primary, 0.)
    np.testing.assert_allclose(final_deep.rf_A_forest.values[0, 0, -1], [0., 3., 0.])
    np.testing.assert_allclose(total_carbon(final_deep), total_carbon(opening))

    # Request exceeding eligible primary area (24 Mha remaining) must raise explicitly.
    with pytest.raises(ValueError, match="annual source area exceeded"):
        apply_annual_events(opening, layout, 10.5, [[25., 6., 2.]], weights,
                            [[[0.8, 0.25]]], [[[[0.4], [0.4]]]])


def test_common_capacity_leaves_unrepresented_tissues_out_of_the_minimum():
    area = np.array([10., 10., 10.])
    live = np.array([[2., 1.], [2., 0.], [0., 0.]])
    mortality = np.array([[0.5, 0.1], [0.5, 0.], [0., 0.]])
    fire = np.array([[0.5, 0.1], [0.5, 0.], [0., 0.]])
    retained, renewed, assigned_fire, assigned_mortality = split_loss_area(area, live, mortality, fire, 0.07)
    fractions = 0.07 * np.array([1/6, 1/3, 0.])
    np.testing.assert_allclose(renewed, fractions * area)
    np.testing.assert_allclose(retained + renewed, area)
    np.testing.assert_allclose(assigned_fire + assigned_mortality, (live + fire + mortality) * fractions[:, None])
    assert np.all(assigned_fire <= fire)
    assert np.all(assigned_mortality <= mortality)


def test_natural_renewal_relabels_both_classes_without_moving_carbon_twice():
    layout = renewal_layout(('m1', 'm2'))
    opening = layout.empty_state(10.)
    opening.rf_A_primary.values[:] = [[10.], [12.]]
    opening.rf_W_primary.values[:] = 1.
    opening.rf_F_primary.values[:] = 0.2
    opening.rf_A_forest.loc[dict(forest_class='primf', birth_time=0.5)] = 5.
    opening.rf_A_forest.loc[dict(forest_class='secdf', birth_time=8.5)] = 15.
    opening.rf_W_forest.values[:] = opening.rf_A_forest.values * 0.1
    opening.rf_F_forest.values[:] = opening.rf_A_forest.values * 0.01
    opening.rf_A_nonforest.values[:] = 12.
    opening.rf_C_nonforest.values[:] = 0.24
    shape = (2, 1, 3)
    dead = DeadCarbonRates(layout.members, layout.biomes, layout.products,
                           np.full((2, 2), 0.1), np.full((2, 2), 0.02),
                           np.full((2, 2), 0.4), np.full((2, 2, 1), 0.05))
    rates = RegionalRates(np.full(shape, 0.01), np.full(shape, 0.03), np.full(shape, 0.01),
                          np.zeros(shape), np.zeros(shape), np.broadcast_to([1., 0., 0.2], shape), (dead,))
    no_renewal = replace(layout, renewal_fraction=0.)
    before = opening.copy(deep=True)
    for t0, t1 in ((10., 10.5), (10.5, 11.)):
        slots = np.nonzero(np.any(before.rf_A_forest.values > 0, axis=0))
        factors = np.full((2, len(slots[0])), 0.8)
        active = ActiveAgeProduction(slots, factors, np.zeros_like(factors), np.zeros_like(factors, dtype=bool))
        dense = np.full((2, 1, 2, len(layout.forest_classes), len(layout.births)), 0.8)
        baseline, old_flux = advance_carbon(before, no_renewal, t0, t1, rates, dense)
        after, new_flux = advance_carbon(before, layout, t0, t1, rates, active)
        layout.validate(after, t1)
        for name in old_flux:
            xr.testing.assert_identical(old_flux[name], new_flux[name])
        for name in baseline:
            if not name.startswith("rf_A_") and name != "rf_W_nat":
                xr.testing.assert_identical(baseline[name], after[name])
        # Compare explicit nat_indices, omitted nat_indices, and dense factor evaluation of rf_W_nat.
        ri_n, ki_n = np.nonzero(np.any(before.rf_A_forest.values > 0, axis=(0, 2)))
        g_nat_exp = np.full((2, ri_n.size), 0.8)
        sparse_explicit = ActiveAgeProduction(
            slots, factors, np.zeros_like(factors), np.zeros_like(factors, dtype=bool),
            nat_indices=(ri_n, ki_n), nat_factors=g_nat_exp,
        )
        dense_after, dense_flux = advance_carbon(before, layout, t0, t1, rates, dense)
        nat_after, nat_flux = advance_carbon(before, layout, t0, t1, rates, sparse_explicit)
        for name in dense_flux:
            xr.testing.assert_allclose(new_flux[name], dense_flux[name])
            xr.testing.assert_allclose(new_flux[name], nat_flux[name])
        xr.testing.assert_allclose(after.rf_W_nat, dense_after.rf_W_nat)
        xr.testing.assert_allclose(after.rf_W_nat, nat_after.rf_W_nat)
        from oscar._core._model._modules.physical_land import advance_live_carbon
        step_n = advance_live_carbon(before.rf_W_nat.values[:, ri_n, ki_n],
                                     rates.production[:, ri_n, 0] * 0.8,
                                     rates.mortality[:, ri_n, 0], rates.fire[:, ri_n, 0], t1 - t0)
        supply_n = step_n.carbon + step_n.mortality + step_n.fire
        retained_n = (1. - 0.07) + 0.07 * (step_n.carbon / supply_n)
        expected_nat = before.rf_W_nat.values.copy()
        expected_nat[:, ri_n, ki_n] = step_n.carbon / retained_n
        np.testing.assert_allclose(after.rf_W_nat.values, expected_nat)
        assert np.all(new_flux.renewed_area.values > 0.)
        assert np.all(new_flux.renewal_attributed_fire.values > 0.)
        assert np.all(new_flux.renewal_attributed_mortality.values > 0.)
        for forest_class in layout.forest_classes:
            extra = before.rf_A_primary if forest_class == 'primf' else 0.
            start_area = before.rf_A_forest.sel(forest_class=forest_class).sum('birth_time') + extra
            extra = after.rf_A_primary if forest_class == 'primf' else 0.
            end_area = after.rf_A_forest.sel(forest_class=forest_class).sum('birth_time') + extra
            np.testing.assert_allclose(end_area, start_area, rtol=0., atol=1.e-13)
        if t0 == 10.:
            for pool in ('W', 'F'):
                assert np.count_nonzero(after['rf_' + pool + '_forest'].sel(birth_time=10.5)) == 0
            np.testing.assert_allclose(after.rf_A_forest.sel(birth_time=10.5), new_flux.renewed_area)
        before = after
    np.testing.assert_array_equal(opening.rf_A_forest.sel(birth_time=10.5), 0.)
