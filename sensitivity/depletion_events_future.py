"""Cohort event routing for the future depletion sensitivity."""
import numpy as np
import xarray as xr

from oscar._core._model._modules.regional_forest_age import (
    AGE_SUPPORT,
    LAND_ACTION,
    _flat_sources,
    _independent_state,
    _select_oldest_primary_harvest,
    _store_flat,
    event_age_summary,
    secondary_stand_harvest,
    select_joint_block,
    select_ranked_area,
    total_carbon,
    valid_event_weights,
    validate_purpose_rank,
)


def apply_annual_events(state, layout, time, event_area, weights, pwood, phwp, *, purpose_rank=None, selection_only=False,
                        cohort_ages=None, cancel_mask=None, weight_overrides=None, _resolve_harvest=None,
                        secondary_depletion_trial=None):
    """Select annual activities once and route the same actual source stocks.

    weights have (region,event,source_slot) shape. Event areas are annual Mha.
    Conversions precede harvest, but newly received land cannot be reused.
    Mortality and products from the event are stocks, not continuous inputs.
    purpose_rank explicitly maps two cohort harvest IDs to youngest/oldest.
    Their positive weights must be uniform within each row; zeros retain hard
    eligibility. All carbon routing remains shared with weighted selection.
    A carbon-based harvest request resolves within its own source group,
    after existing conversions have reserved their opening parcels.
    """
    if len(layout.members) != 1:
        raise ValueError("Annual event kernel requires one member; native update batches members")
    layout.validate(state, time)
    ranked_source = validate_purpose_rank(layout, purpose_rank)
    r, e, b, p = len(layout.regions), len(layout.events), len(layout.biomes), len(layout.products)
    m, slots = len(layout.members), layout.slots
    s = len(slots)
    event_area, weights, pwood, phwp = map(lambda x: np.asarray(x, dtype=float), (event_area, weights, pwood, phwp))
    if not valid_event_weights(weights, (r, e, s)):
        raise ValueError("invalid annual event input shape or value")
    if weight_overrides is not None and (purpose_rank is not None or any(
            not 0 <= row < e or not valid_event_weights(values, (r, s))
            for row, values in weight_overrides.items())):
        raise ValueError("invalid annual event weight overrides")
    for value, shape in ((event_area, (r, e)), (pwood, (m, r, b)), (phwp, (m, r, b, p))):
        if value.shape != shape or not np.all(np.isfinite(value)) or np.any(value < 0):
            raise ValueError("invalid annual event input shape or value")
    if np.any(pwood > 1) or np.any(phwp.sum(axis=-1) > 1):
        raise ValueError("routing fractions exceed one")
    if time not in layout.births and np.any(event_area > 0):
        raise ValueError("annual event time has no reserved birth coordinate")
    classes = {c.class_id: c for c in layout.classes}
    biome = {c.class_id: layout.biomes.index(c.biome) for c in layout.classes}
    area, wood, other = _flat_sources(state, layout, pwood)
    available = area.copy()
    selected = np.zeros((r, e, s))
    # Form the ordinary activity proposal, then cancel specified parcels.
    # The experiment never reallocates a cancelled parcel to refill demand.
    if cancel_mask is not None:
        cancel_mask = np.asarray(cancel_mask)
        if cancel_mask.dtype != np.dtype(bool) or cancel_mask.shape != (r, e, s):
            raise ValueError("post-proposal cancellation requires a Boolean parcel mask")
        if purpose_rank is not None:
            raise ValueError("post-proposal cancellation is not combined with purpose_rank")
        proposed_selected = np.zeros_like(selected)
    groups = layout.event_index_groups
    deferred_group = None
    if _resolve_harvest is not None:
        deferred_source, resolve = _resolve_harvest
        deferred_group = ("harvest", deferred_source)
        # Other harvest groups have disjoint source columns. Select the common
        # activities first, so the request sees the complete common proposal.
        groups = sorted(groups, key=lambda group: group[:2] == deferred_group)
        event_area = event_area.copy()
    for kind, source, rows, cols in groups:
        if kind == "harvest" and source == ranked_source:
            for ri in range(r):
                d = event_area[ri, rows]
                if not np.any(d):
                    continue
                w = weights[ri][np.ix_(rows, cols)]
                for row_weights in w:
                    positive = row_weights[row_weights > 0]
                    if positive.size and np.any(positive != positive[0]):
                        raise ValueError("purpose_rank cannot combine nonuniform preference weights")
                if cohort_ages is None:
                    ages = np.maximum(time - np.array([slots[i][1] for i in cols]), 0.)
                else:
                    lookup = {float(birth): float(age) for birth, age in zip(layout.births, cohort_ages)}
                    ages = np.array([lookup[float(slots[i][1])] for i in cols], dtype=float)
                h = select_ranked_area(available[ri, cols], ages, w > 0, d,
                                       [purpose_rank[layout.events[i].event_id] for i in rows])
                selected[ri][np.ix_(rows, cols)] = h
                available[ri, cols] -= h.sum(axis=0)
            continue
        if (kind, source) == deferred_group:
            d, weight_overrides = resolve(area, wood, other, selected, rows)
            if d.shape != (r, len(rows)) or not np.all(np.isfinite(d)) or np.any(d < 0):
                raise ValueError("invalid annual event input shape or value")
            if time not in layout.birth_index and np.any(d > 0):
                raise ValueError("annual event time has no reserved birth coordinate")
            event_area[:, rows] = d
        else:
            d = event_area[:, rows]
        if not np.any(d):
            continue
        w = weights[np.ix_(range(r), rows, cols)]
        if weight_overrides is not None:
            for position, row in enumerate(rows):
                if row in weight_overrides:
                    w[:, position] = weight_overrides[row][:, cols]
        row_selections = {layout.events[row].selection for row in rows}
        if kind == "harvest" and source == layout.primary_class and row_selections != {"proportional"}:
            if row_selections != {"oldest"}:
                raise ValueError("primary harvest only supports uniform proportional or oldest selection per group")
            col_slots = [slots[c] for c in cols]
            h = _select_oldest_primary_harvest(
                available[:, cols], w, d, col_slots, time, cohort_ages, layout.births)
        else:
            if classes[source].role != "forest_cohort":
                # Primary non-harvest requests use equal weights per eligible area,
                # whether unaged or dated. Nonforest has one slot.
                w = (w > 0).astype(float)
            h = select_joint_block(available[:, cols], w, d)
        if cancel_mask is not None:
            for ri in range(r):
                proposed_selected[ri][np.ix_(rows, cols)] = h[ri]
            h = np.where(cancel_mask[:, rows][:, :, cols], 0., h)
        for ri in range(r):
            if not np.any(d[ri]):
                continue
            selected[ri][np.ix_(rows, cols)] = h[ri]
            available[ri, cols] -= h[ri].sum(axis=0)
    tolerance = 1e-10 * max(1., float(area.sum()))
    if np.any(available < -tolerance):
        raise ValueError("annual source area exceeded")
    available = np.maximum(available, 0.)
    # The secondary-harvest preview only needs opening stocks and this selection.
    if selection_only:
        return area, wood, other, selected
    # Partition once: every event and the remaining parcel use the same donor.
    denominator = available + selected.sum(axis=1)
    remaining = np.divide(available, denominator, out=np.zeros_like(area), where=denominator > 0)
    depleted_secondary_area = None
    if secondary_depletion_trial is not None:
        if secondary_depletion_trial not in ('retain', 'reset'):
            raise ValueError('unknown secondary depletion trial rule')
        secondary_rows = [i for i, ev in enumerate(layout.events) if secondary_stand_harvest(ev)]
        secondary_cut = selected[:, secondary_rows].sum(axis=1)
        # The test is per opening cohort, after disjoint conversion and harvest
        # parcels. Allow only floating-point residue. An empty donor with no
        # live carbon removed by this cut is never treated as a new stand.
        area_roundoff = 64 * np.finfo(area.dtype).eps * area
        exhausted = (available <= area_roundoff) & ((wood[0] > 0.) | (other[0] > 0.))
        depleted_secondary_area = np.where(exhausted, secondary_cut, 0.)
    new_area = available.copy()
    new_wood, new_other = wood * remaining[None, :, :], other * remaining[None, :, :]
    out = _independent_state(state)
    # Most activities use a single current source class and only a small
    # fraction of reserved birth slots. Do not multiply its structural zeros.
    taken_w, taken_f = np.zeros((m, r, e)), np.zeros((m, r, e))
    # Keep the full-axis area reductions and only materialize stock fractions
    # on the actual selected source columns for each event.
    event_amount = selected.sum(axis=-1)
    slot_at = {slot: i for i, slot in enumerate(slots)}
    fractions = {}
    for ei in range(e):
        if not np.any(event_amount[:, ei]):
            continue
        columns = np.flatnonzero(np.any(selected[:, ei] > 0, axis=0))
        amounts = selected[:, ei, columns]
        donor = denominator[:, columns]
        part = np.divide(amounts, donor, out=np.zeros_like(amounts), where=donor > 0.)
        fractions[ei] = columns, part
        taken_w[:, :, ei] = np.einsum("rs,mrs->mr", part, wood[..., columns])
        taken_f[:, :, ei] = np.einsum("rs,mrs->mr", part, other[..., columns])
    hwp_added = np.zeros((m, r, e, p))
    cwd_added, soil_added = np.zeros((m, r, e)), np.zeros((m, r, e))
    # Partition old biome dead stocks once, alongside the source parcels.
    # Repeated event-by-event subtraction can leave a negative roundoff tail
    # when the last square hectare leaves a biome.
    area_transfer = np.zeros((r, b, b))
    slot_biomes = np.fromiter((biome[c] for c, _ in slots), dtype=np.intp, count=s)
    # Accumulate repeated biomes in the original source-slot order.
    np.add.at(area_transfer, (slice(None), slot_biomes, slot_biomes), available)
    out.rf_C_cwd.values[:] = 0.
    out.rf_C_soil.values[:] = 0.
    for ei, ev in enumerate(layout.events):
        amount = event_amount[:, ei]
        if not np.any(amount):
            continue
        if ev.vegetation_action == "unresolved":
            raise ValueError("nonzero event has unresolved vegetation semantics: " + ev.event_id)
        sb, tb = biome[ev.source_class], biome[ev.target_class]
        area_transfer[:, sb, tb] += amount
        if ev.kind == "harvest" and (ev.vegetation_action != "clear" or sb != tb):
            raise ValueError("harvest must clear within its biome")
        retained = ev.vegetation_action == "retain"
        if not retained:
            hwp_added[:, :, ei] = taken_w[:, :, ei, None] * phwp[:, :, sb, :]
            cwd_added[:, :, ei] = taken_w[:, :, ei] - hwp_added[:, :, ei].sum(axis=-1)
            soil_added[:, :, ei] = taken_f[:, :, ei]
            out.rf_C_hwp.values[:, :, sb, :] += hwp_added[:, :, ei]
            out.rf_C_cwd.values[:, :, tb] += cwd_added[:, :, ei]
            out.rf_C_soil.values[:, :, tb] += soil_added[:, :, ei]
        target = classes[ev.target_class]
        if secondary_stand_harvest(ev):
            # Carbon already left with the clear-cut fraction. Put the area back.
            if secondary_depletion_trial == 'reset':
                columns = fractions[ei][0]
                restarted = depleted_secondary_area[:, columns] > 0.
                cut = selected[:, ei, columns]
                new_area[:, columns] += np.where(restarted, 0., cut)
                # The live W/F set aside for all activities is routed above.
                # Only the secondary parcel that stays forest gets a birth.
                ti = slot_at[(ev.target_class, time)]
                new_area[:, ti] += np.where(restarted, cut, 0.).sum(axis=-1)
            else:
                for si in fractions[ei][0]:
                    new_area[:, si] += selected[:, ei, si]
        elif ev.age_action != "keep":
            target_birth = time if target.role == "forest_cohort" else None
            ti = slot_at[(ev.target_class, target_birth)]
            new_area[:, ti] += amount
            if retained:
                new_wood[:, :, ti] += taken_w[:, :, ei]
                new_other[:, :, ti] += taken_f[:, :, ei]
        else:
            # Retained forest relabeling alone needs each original birth slot.
            columns, part = fractions[ei]
            for j, si in enumerate(columns):
                ti = slot_at[(ev.target_class, slots[si][1])]
                new_area[:, ti] += selected[:, ei, si]
                new_wood[:, :, ti] += wood[:, :, si] * part[:, j][None, :]
                new_other[:, :, ti] += other[:, :, si] * part[:, j][None, :]
    area_partition = area_transfer.sum(axis=-1, keepdims=True)
    fraction_transfer = np.divide(area_transfer, area_partition,
                                  out=np.broadcast_to(np.eye(b), (r, b, b)).copy(),
                                  where=area_partition > 0)
    for name in ("rf_C_cwd", "rf_C_soil"):
        out[name].values[:] += np.einsum("mrs,rst->mrt", state[name].values, fraction_transfer)
    _store_flat(out, layout, new_area, new_wood, new_other)
    out = out.assign_coords(year=float(time))
    residual = (total_carbon(out) - total_carbon(state)).values
    if np.any(abs(residual) > 1e-10 * np.maximum(1., total_carbon(state).values)):
        raise ValueError("annual event carbon budget failed")
    layout.validate(out, time)
    birth = np.array([np.nan if slot_birth is None else slot_birth for _, slot_birth in slots], dtype=float)
    if cohort_ages is None:
        source_age = time - birth
    else:
        lookup = {float(value): float(age) for value, age in zip(layout.births, cohort_ages)}
        source_age = np.array([np.nan if not np.isfinite(item) else lookup[float(item)] for item in birth], dtype=float)
    area_age, removed_w_age, removed_f_age, hwp_age = event_age_summary(
        selected, fractions, wood, other, layout, time, phwp, cohort_ages=cohort_ages)
    ledger = xr.Dataset({
        "requested_area": (("reg_land", "event"), event_area),
        "executed_area": (("reg_land", "event"), event_amount),
        "selected_area": (("reg_land", "event", "source_slot"), selected),
        "source_area": (("reg_land", "source_slot"), area),
        "source_wood": (("config", "reg_land", "source_slot"), wood),
        "source_other": (("config", "reg_land", "source_slot"), other),
        "removed_wood": (("config", "reg_land", "event"), taken_w),
        "removed_other": (("config", "reg_land", "event"), taken_f),
        "hwp_added": (("config", "reg_land", "event", "box_hwp"), hwp_added),
        "cwd_added": (("config", "reg_land", "event"), cwd_added),
        "soil_added": (("config", "reg_land", "event"), soil_added),
        "budget_residual": ("config", residual),
        "source_birth_time": ("source_slot", birth),
        "source_age": ("source_slot", source_age),
        "source_class": ("source_slot", [slot_class for slot_class, _ in slots]),
        "area_by_age": (("reg_land", "land_action", "age_support"), area_age),
        "removed_W_by_age": (("config", "reg_land", "land_action", "age_support"), removed_w_age),
        "removed_F_by_age": (("config", "reg_land", "land_action", "age_support"), removed_f_age),
        "HWP_by_age": (("config", "reg_land", "land_action", "age_support", "box_hwp"), hwp_age),
    }, coords=dict(config=list(layout.members), reg_land=list(layout.regions), event=[ev.event_id for ev in layout.events], box_hwp=list(layout.products), source_slot=np.arange(s), age_support=list(AGE_SUPPORT), land_action=list(LAND_ACTION)))
    for name in ledger.data_vars:
        if name == "source_class":
            continue
        ledger[name].attrs["units"] = "yr" if name in ("source_birth_time", "source_age") else "Mha" if "area" in name else "PgC"
    if cancel_mask is not None:
        ledger["proposed_selected_area"] = (("reg_land", "event", "source_slot"), proposed_selected)
        ledger.proposed_selected_area.attrs.update(units="Mha", definition="Original current-state proposal before cancellation; no replacement")
    if depleted_secondary_area is not None:
        ledger['secondary_depletion_area'] = (('reg_land', 'source_slot'), depleted_secondary_area)
        ledger.secondary_depletion_area.attrs['units'] = 'Mha'
    return out, ledger
