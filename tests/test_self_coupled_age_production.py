"""Native self-coupled production and its calendar-cohort controls."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from oscar._core._model._modules.dynamic_reference import BIOMES, ReferenceCoefficients, advance_reference
from oscar._core._model._modules.land_geometry import EventSpec, LandClass
from oscar._core._model._modules.physical_land import advance_live_carbon
from oscar._core._model._modules.regional_forest_age import RegionalLayout, total_carbon
from oscar._core._model._modules import regional_forest_age_reference as native
from oscar._core._model._modules.regional_forest_age_native import (
    RENEWAL_EXCHANGES, SELF_COUPLED_NPP_EXCHANGES,
)
from oscar._core._model._modules.self_coupled_age_production import SelfCoupledAgeProduction


@pytest.fixture
def model_case():
    layout = RegionalLayout(
        regions=("R",),
        members=("a", "b"),
        classes=(
            LandClass("primf", "Forest", "forest_unaged"),
            LandClass("secdf", "Forest", "forest_cohort"),
            LandClass("crop", "Cropland", "nonforest"),
        ),
        births=(1990.5, *np.arange(2022.5, 2032.5)),
        biomes=BIOMES,
        products=("short", "long"),
        events=(EventSpec("crop_to_secdf", "crop", "secdf", "conversion", "retain",
                          "reset", "proportional", "source_p_wood"),),
        source_members=(11, 38),
        age_primary=True,
        renewal_fraction=.07,
    )
    area = xr.DataArray([[20., 0., 80.]], dims=("reg_land", "luh_class"),
                        coords={"reg_land": ["R"], "luh_class": ["primf", "secdf", "crop"]})
    state = native.initialize_native_forest_state(layout, area, year=2022.)
    state.rf_A_primary.values[:] = 17.
    state.rf_W_primary.values[:] = 1.7
    state.rf_F_primary.values[:] = .2
    state.rf_A_nonforest.values[:] = 75.
    state.rf_C_nonforest.values[:] = .8
    old_secondary = dict(forest_class="secdf", birth_time=1990.5)
    old_primary = dict(forest_class="primf", birth_time=1990.5)
    state.rf_A_forest.loc[old_secondary] = 5.
    state.rf_W_forest.loc[old_secondary] = .1
    state.rf_F_forest.loc[old_secondary] = .05
    state.rf_A_forest.loc[old_primary] = 3.
    state.rf_W_forest.loc[old_primary] = 1.
    state.rf_F_forest.loc[old_primary] = .08
    state.rf_W_nat.loc[dict(birth_time=1990.5)] = .02
    state.rf_ref_live.values[..., 0] = [[.1], [.15]]

    live_shape = (2, 1, 6)
    soil_shape = (2, 1, 5)
    production = np.broadcast_to([.003, .007, .001, .002, .002, .0], live_shape)
    coefficients = ReferenceCoefficients(
        layout.parameter_ids, layout.regions, "fixed_calibration",
        live_production=production,
        live_mortality=np.broadcast_to([.025, .3, .042, .06, .06, 0.], live_shape),
        live_fire=np.full(live_shape, .01),
        live_crop=np.zeros(live_shape),
        live_graz=np.zeros(live_shape),
        live_cwd_fraction=np.broadcast_to([1., 0., 0., 0., 0., 0.], live_shape),
        cwd_loss=np.full(soil_shape, .05),
        soil_environment_loss=np.full(soil_shape, .01),
        soil_input_exponent=np.zeros(soil_shape),
        soil_input_cap=np.full(soil_shape, 2.),
        fall_anchor=np.ones(soil_shape),
        cwd_resp_fraction=np.full(soil_shape, .3),
    )
    rates = SimpleNamespace(production=production, mortality=coefficients.live_mortality,
                            fire=coefficients.live_fire)
    rule = SelfCoupledAgeProduction(layout.regions, [8.])
    return layout, state, rates, coefficients, rule


def test_midpoint_uses_the_live_cohort_and_independent_mature_density(model_case):
    layout, state, rates, _, rule = model_case
    reference = np.array([[.1], [.15]])
    prepared = rule.prepare(layout, state, rates, 2022., 2022.5, reference)
    region, forest, birth = prepared.indices
    assert list(zip(region, forest, birth)) == [(0, 0, 0), (0, 1, 0)]

    canopy = -np.expm1(-(2022.25 - 1990.5) / 8.)
    w0 = .02  # undisturbed natural trajectory shared by thinned secdf and primf of same birth time
    initial_factor = (1. + .32) * canopy - .32 * w0 / .1
    prediction = advance_live_carbon(w0, .003 * initial_factor, .025, .01, .25)
    load = prediction.carbon / .1
    expected = (1. + .32) * canopy - .32 * load
    assert prepared.factors[0, 0] == pytest.approx(expected)
    assert prepared.wood_load[0, 0] == pytest.approx(load)
    # Thinned secondary (u_actual=0.2) and intact primary share identical g(a) from u_nat(a).
    np.testing.assert_array_equal(prepared.factors[:, 0], prepared.factors[:, 1])
    np.testing.assert_array_equal(prepared.wood_load[:, 0], prepared.wood_load[:, 1])
    assert (prepared.factors[:, 0] != prepared.factors[0, 0]).any()

    state.rf_W_nat.loc[dict(birth_time=1990.5)] = 1. / 3.
    clamped = rule.prepare(layout, state, rates, 2022., 2022.5, reference)
    np.testing.assert_array_equal(clamped.wood_load_clamped, True)
    np.testing.assert_allclose(clamped.factors[:, 0], 1. - 1.32 * (1. - canopy))
    np.testing.assert_allclose(clamped.factors[:, 1], 1. - 1.32 * (1. - canopy))


def test_birth_controls_are_applied_to_the_same_birth_slot_over_time(model_case):
    layout, state, rates, _, rule = model_case
    newborn = dict(forest_class="secdf", birth_time=2022.5)
    state.rf_A_forest.loc[newborn] = xr.DataArray([2., 0.], dims=("config",)).expand_dims(reg_land=["R"], axis=1)
    state.rf_W_forest.loc[newborn] = xr.DataArray([.012, 0.], dims=("config",)).expand_dims(reg_land=["R"], axis=1)
    reference = np.array([[.1], [.15]])
    control = dict(birth_cutoff=2022.)
    for time in (2022.5, 2030.):
        on = rule.prepare(layout, state, rates, time, time + .5, reference)
        future = on.indices[-1] > 0
        assert future.sum() == 1
        later_off = replace(rule, future_enabled=False, **control).prepare(layout, state, rates, time, time + .5, reference)
        earlier_off = replace(rule, existing_enabled=False, **control).prepare(layout, state, rates, time, time + .5, reference)
        canopy_only = replace(rule, future_wood_maintenance_load=0., **control).prepare(layout, state, rates, time, time + .5, reference)
        np.testing.assert_array_equal(later_off.factors[:, future], 1.)
        np.testing.assert_array_equal(later_off.factors[:, ~future], on.factors[:, ~future])
        np.testing.assert_array_equal(earlier_off.factors[:, future], on.factors[:, future])
        np.testing.assert_array_equal(earlier_off.factors[:, ~future], 1.)
        np.testing.assert_array_equal(canopy_only.factors[:, ~future], on.factors[:, ~future])
        assert canopy_only.factors[0, future].item() == -np.expm1(-(time + .25 - 2022.5) / 8.)
        assert canopy_only.factors[1, future].item() == 1.


def test_reference_density_is_required_only_for_present_cohorts(model_case):
    layout, state, rates, _, rule = model_case
    reference = np.array([[.1], [0.]])
    with pytest.raises(ValueError, match="mature reference wood density"):
        rule.prepare(layout, state, rates, 2022., 2022.5, reference)
    state.rf_A_forest.values[1] = 0.
    state.rf_W_forest.values[1] = 0.
    state.rf_F_forest.values[1] = 0.
    prepared = rule.prepare(layout, state, rates, 2022., 2022.5, reference)
    np.testing.assert_array_equal(prepared.factors[1], 1.)
    np.testing.assert_array_equal(prepared.wood_load[1], 0.)
    np.testing.assert_array_equal(prepared.wood_load_clamped[1], False)


def test_native_coupling_has_comparable_off_arm_and_closes_the_carbon_budget(model_case):
    layout, initial, rates, coefficients, rule = model_case
    initial.rf_W_nat.loc[dict(birth_time=1990.5)] = .33
    years = np.arange(2022, 2033)
    crop_conversion = np.zeros((len(years), 1, 1))
    crop_conversion[1:, 0, 0] = .1
    forcing = xr.Dataset(
        {"D_CO2": ("year", np.zeros(len(years))), "D_Tl": ("year", np.zeros(len(years))),
         "r_Pl": ("year", np.ones(len(years))),
         "event_area": (("year", "reg_land", "event"), crop_conversion)},
        coords={"year": years, "reg_land": ["R"], "event": ["crop_to_secdf"]},
    )
    area_by_biome = native.biome_area(initial, layout)
    area_zero = xr.zeros_like(area_by_biome, dtype=float)
    regional_zero = area_zero.sum("bio_land")
    pwood = xr.full_like(area_zero, .75)
    phwp = xr.full_like(area_zero.expand_dims(box_hwp=["short", "long"], axis=-1), .2)
    parameters = xr.Dataset({"Aland_pi": area_by_biome, "Efire_pi": area_zero, "rf_NBP_pi": regional_zero,
                             "rf_ref_nbp_pi": area_zero, "rf_p_wood": pwood, "rf_p_hwp": phwp})
    losses = np.full((2, 1, 5, 2), .05)
    regular = ["rf_NBP", "rf_NPP_F", "rf_NPP_W", "rf_forest_area_mean", "rf_budget_residual"]
    observed_reference = []
    original_prepare = rule.prepare

    def capture_reference(layout, state, rates, left, right, w_mat_mid, **kwargs):
        observed_reference.append(w_mat_mid.copy())
        return original_prepare(layout, state, rates, left, right, w_mat_mid, **kwargs)

    with patch.object(native, "fast_native_coefficients", return_value=coefficients), \
         patch.object(native, "cached_hwp_loss", return_value=losses), \
         patch.object(SelfCoupledAgeProduction, "prepare", side_effect=capture_reference):
        active_model = native.build_native_forest_age_model(layout, age_production=rule)
        on, final_on = active_model(initial, parameters, forcing, dtype=np.float64, nt=2, adapt_nt=False,
                                    scheme="imex", get_final=True, keep_prog=False,
                                    var_keep=regular + list(RENEWAL_EXCHANGES) + list(SELF_COUPLED_NPP_EXCHANGES))
        off_model = native.build_native_forest_age_model(layout)
        off, final_off = off_model(initial, parameters, forcing, dtype=np.float64, nt=2, adapt_nt=False,
                                   scheme="imex", get_final=True, keep_prog=False,
                                   var_keep=regular + list(RENEWAL_EXCHANGES))

    start_reference = native._reference_state(initial, layout, 2022.)
    end_reference = advance_reference(start_reference, coefficients, .5)
    np.testing.assert_array_equal(observed_reference[0],
                                  .5 * (start_reference.live[..., 0] + end_reference.state.live[..., 0]))
    xr.testing.assert_equal(final_on.rf_ref_live, final_off.rf_ref_live)
    for name, pool in (("rf_NPP_W", 0), ("rf_NPP_F", 1)):
        np.testing.assert_allclose(off[name].isel(year=slice(1, None)),
                                   off.rf_forest_area_mean.isel(year=slice(1, None)) * rates.production[..., pool],
                                   rtol=0., atol=1e-13)
        assert float(abs(on[name] - off[name]).max()) > 1e-4
    for output, final in ((on, final_on), (off, final_off)):
        np.testing.assert_allclose(total_carbon(final) - total_carbon(initial),
                                   output.rf_NBP.sum(("year", "reg_land")), rtol=0., atol=1e-12)
        assert float(abs(output.rf_budget_residual).max()) < 1e-12
        assert output.rf_renewed_area.dims == ("year", "config", "reg_land", "forest_class")
        assert output.rf_renewal_attributed_fire.tissue.values.tolist() == ["W", "F"]
        assert bool((output.rf_renewed_area.isel(year=slice(1, None)) > 0.).all())
    assert float(on.rf_sec_min_u.min()) >= 0.
    assert float(on.rf_sec_min_u.max()) <= 1.
    assert float(on.rf_sec_max_g.max()) <= 1.32
    assert float(on.rf_prim_u_clamped_area_frac.max()) > 0.
    assert float(on.rf_prim_u_clamped_area_frac.max()) <= 1.


def _run_native_pair(layout, initial, forcing, parameters, rule, coefficients, losses):
    regular = ["rf_NBP", "rf_NPP_W", "rf_NPP_F", "rf_budget_residual"]
    with patch.object(native, "fast_native_coefficients", return_value=coefficients), \
         patch.object(native, "cached_hwp_loss", return_value=losses):
        model = native.build_native_forest_age_model(layout, age_production=rule)
        return model(initial, parameters, forcing, dtype=np.float64, nt=2, adapt_nt=False,
                     scheme="imex", get_final=True, keep_prog=False,
                     var_keep=regular + list(SELF_COUPLED_NPP_EXCHANGES))


def test_secondary_stand_thinning_leaves_natural_wood_and_multiplier_invariant(model_case):
    layout, initial, _, coefficients, rule = model_case
    years = np.arange(2022, 2033)
    forcing = xr.Dataset(
        {"D_CO2": ("year", np.zeros(len(years))), "D_Tl": ("year", np.zeros(len(years))),
         "r_Pl": ("year", np.ones(len(years))),
         "event_area": (("year", "reg_land", "event"), np.zeros((len(years), 1, 1)))},
        coords={"year": years, "reg_land": ["R"], "event": ["crop_to_secdf"]},
    )
    area_by_biome = native.biome_area(initial, layout)
    area_zero = xr.zeros_like(area_by_biome, dtype=float)
    regional_zero = area_zero.sum("bio_land")
    parameters = xr.Dataset({
        "Aland_pi": area_by_biome, "Efire_pi": area_zero, "rf_NBP_pi": regional_zero,
        "rf_ref_nbp_pi": area_zero, "rf_p_wood": xr.full_like(area_zero, .75),
        "rf_p_hwp": xr.full_like(area_zero.expand_dims(box_hwp=["short", "long"], axis=-1), .2),
    })
    losses = np.full((2, 1, 5, 2), .05)

    baseline_init = initial.copy(deep=True)
    thinned_init = initial.copy(deep=True)
    # Remove 90% of standing secondary live wood while leaving area, birth time, and rf_W_nat identical.
    thinned_init.rf_W_forest.loc[dict(forest_class="secdf", birth_time=1990.5)] *= 0.1
    assert float(abs(baseline_init.rf_W_forest - thinned_init.rf_W_forest).max()) > 0.

    out_base, final_base = _run_native_pair(layout, baseline_init, forcing, parameters, rule, coefficients, losses)
    out_thin, final_thin = _run_native_pair(layout, thinned_init, forcing, parameters, rule, coefficients, losses)

    # Even with booked natural renewal (which slightly changes renewed area under thinned W),
    # the natural density trajectory rf_W_nat and multiplier diagnostics stay bit-for-bit identical.
    xr.testing.assert_identical(final_base.rf_W_nat, final_thin.rf_W_nat)
    xr.testing.assert_identical(out_base.rf_sec_min_u, out_thin.rf_sec_min_u)
    xr.testing.assert_identical(out_base.rf_sec_max_g, out_thin.rf_sec_max_g)

    # With fixed cohort areas (renewal_fraction=0), total forest NPP is also bit-for-bit invariant under thinning.
    fixed_area = replace(layout, renewal_fraction=0.)
    out_fx_base, final_fx_base = _run_native_pair(fixed_area, baseline_init, forcing, parameters, rule, coefficients, losses)
    out_fx_thin, final_fx_thin = _run_native_pair(fixed_area, thinned_init, forcing, parameters, rule, coefficients, losses)
    xr.testing.assert_identical(final_fx_base.rf_W_nat, final_fx_thin.rf_W_nat)
    xr.testing.assert_identical(out_fx_base.rf_NPP_W, out_fx_thin.rf_NPP_W)
    xr.testing.assert_identical(out_fx_base.rf_NPP_F, out_fx_thin.rf_NPP_F)
    xr.testing.assert_identical(out_fx_base.rf_sec_max_g, out_fx_thin.rf_sec_max_g)
    np.testing.assert_allclose(total_carbon(final_fx_thin) - total_carbon(thinned_init),
                               out_fx_thin.rf_NBP.sum(("year", "reg_land")), rtol=0., atol=1e-12)
    np.testing.assert_allclose(total_carbon(final_base) - total_carbon(baseline_init),
                               out_base.rf_NBP.sum(("year", "reg_land")), rtol=0., atol=1e-12)
    np.testing.assert_allclose(total_carbon(final_thin) - total_carbon(thinned_init),
                               out_thin.rf_NBP.sum(("year", "reg_land")), rtol=0., atol=1e-12)


def test_natural_wood_tracks_undisturbed_primary_under_booked_renewal(model_case):
    layout, _, _, coefficients, rule = model_case
    births = (2021.5, *np.arange(2022.5, 2045.5))
    long_layout = replace(layout, births=tuple(births))
    area = xr.DataArray([[20., 0., 80.]], dims=("reg_land", "luh_class"),
                        coords={"reg_land": ["R"], "luh_class": ["primf", "secdf", "crop"]})
    state = native.initialize_native_forest_state(long_layout, area, year=2022.)
    state.rf_A_primary.values[:] = 0.
    state.rf_W_primary.values[:] = 0.
    state.rf_F_primary.values[:] = 0.
    state.rf_A_forest.loc[dict(forest_class="primf", birth_time=2021.5)] = 10.
    state.rf_W_forest.loc[dict(forest_class="primf", birth_time=2021.5)] = 0.
    state.rf_F_forest.loc[dict(forest_class="primf", birth_time=2021.5)] = 0.
    state.rf_ref_live.values[..., 0] = [[.1], [.15]]
    years = np.arange(2022, 2045)
    forcing = xr.Dataset(
        {"D_CO2": ("year", np.zeros(len(years))), "D_Tl": ("year", np.zeros(len(years))),
         "r_Pl": ("year", np.ones(len(years))),
         "event_area": (("year", "reg_land", "event"), np.zeros((len(years), 1, 1)))},
        coords={"year": years, "reg_land": ["R"], "event": ["crop_to_secdf"]},
    )
    area_by_biome = native.biome_area(state, long_layout)
    area_zero = xr.zeros_like(area_by_biome, dtype=float)
    regional_zero = area_zero.sum("bio_land")
    parameters = xr.Dataset({
        "Aland_pi": area_by_biome, "Efire_pi": area_zero, "rf_NBP_pi": regional_zero,
        "rf_ref_nbp_pi": area_zero, "rf_p_wood": xr.full_like(area_zero, .75),
        "rf_p_hwp": xr.full_like(area_zero.expand_dims(box_hwp=["short", "long"], axis=-1), .2),
    })
    losses = np.full((2, 1, 5, 2), .05)
    _, final = _run_native_pair(long_layout, state, forcing, parameters, rule, coefficients, losses)

    slot = dict(birth_time=2021.5)
    w_nat = final.rf_W_nat.sel(slot).values
    a_prim = final.rf_A_forest.sel(forest_class="primf", **slot).values
    w_prim = final.rf_W_forest.sel(forest_class="primf", **slot).values / a_prim
    w_mat = final.rf_ref_live.isel(ref_pool=0, drop=True).values
    u_nat = w_nat / w_mat
    u_prim = w_prim / w_mat
    assert np.all(u_prim > 0.1)
    np.testing.assert_allclose(u_nat, u_prim, rtol=0., atol=1e-4)


def test_v2_layout_from_inputs_assigns_oldest_selection_to_primary_harvest():
    from workflows.prepare_regional_forest_age_inputs import layout_from_inputs

    parameters = xr.Dataset(
        coords={"config": [0], "source_config": ("config", [11]), "reg_land": ["R"],
                "bio_land": ["Forest", "Pasture"], "box_hwp": ["short"]},
    )
    events = ["primf_harv", "secmf_harv", "primf_to_pastr", "pastr_to_secdf"]
    metadata = xr.Dataset({
        "class_biome": ("luh_class", ["Forest", "Forest", "Pasture"]),
        "class_role": ("luh_class", ["forest_unaged", "forest_cohort", "nonforest"]),
        "event_source_class": ("event", ["primf", "secdf", "primf", "pastr"]),
        "event_target_class": ("event", ["secdf", "secdf", "pastr", "secdf"]),
        "event_kind": ("event", ["harvest", "harvest", "conversion", "conversion"]),
        "event_vegetation_action": ("event", ["clear", "clear", "clear", "retain"]),
        "event_age_action": ("event", ["reset", "reset", "none", "reset"]),
        "event_retained_split": ("event", ["none", "none", "none", "source_p_wood"]),
    }, coords={"luh_class": ["primf", "secdf", "pastr"], "event": events})

    v1_layout = layout_from_inputs(parameters, metadata, (2020.5,))
    assert all(ev.selection == "proportional" for ev in v1_layout.events)

    v2_layout = layout_from_inputs(parameters, metadata, (2020.5,), primary_harvest_selection="oldest")
    by_id = {ev.event_id: ev.selection for ev in v2_layout.events}
    assert by_id == {
        "primf_harv": "oldest",
        "secmf_harv": "proportional",
        "primf_to_pastr": "proportional",
        "pastr_to_secdf": "proportional",
    }
