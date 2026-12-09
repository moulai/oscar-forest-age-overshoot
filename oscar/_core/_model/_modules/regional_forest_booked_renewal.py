"""Relabel forest after native fire and mortality have been transferred."""

import numpy as np


def split_loss_area(area, live, mortality, fire, share):
    """Partition the existing W/F losses and area by stand renewal status."""
    loss = mortality + fire
    supply = live + loss
    represented = supply > 0.
    supported = np.any(represented, axis=-1)
    loss_fraction = np.divide(loss, supply, out=np.ones_like(supply), where=represented)
    reset = np.where(supported, share * loss_fraction.min(axis=-1), 0.)
    # Compute the complement from live/supply so a fully renewed parcel does
    # not lose its residual positive live carbon to cancellation near one.
    live_fraction = np.divide(live, supply, out=np.zeros_like(supply), where=represented)
    retained = np.where(supported, (1. - share) + share * live_fraction.max(axis=-1), 1.)
    assigned = np.minimum(loss, supply * reset[..., None])
    occupied_fraction = np.divide(assigned, loss, out=np.zeros_like(loss), where=loss > 0.)
    return area * retained, area * reset, fire * occupied_fraction, mortality * occupied_fraction


def _renew(area, wood, other, losses, share):
    mortality, fire = (np.stack(values, axis=-1) for values in zip(*losses, strict=True))
    return split_loss_area(area, np.stack((wood, other), axis=-1), mortality, fire, share)


def apply_booked_renewal(state, layout, birth_index, slots, primary_losses, cohort_losses):
    """Keep end-of-step stocks on survivors and create same-class newborn area.

    Updates the supplied end-of-step state in place. If the same annual slot
    already contains forest, only its area increases. Carbon attributed to
    renewal is a subset of the integrated fire and mortality already booked.
    """
    area = state.rf_A_forest.values
    renewed = np.zeros(area.shape[:-1])
    attributed_fire = np.zeros(renewed.shape + (2,))
    attributed_mortality = np.zeros_like(attributed_fire)
    primary = layout.forest_classes.index(layout.primary_class)
    primary_area = state.rf_A_primary.values
    remaining, born, fire, mortality = _renew(
        primary_area, state.rf_W_primary.values, state.rf_F_primary.values,
        primary_losses, layout.renewal_fraction)
    primary_area[:] = remaining
    renewed[..., primary] = born
    attributed_fire[..., primary, :] = fire
    attributed_mortality[..., primary, :] = mortality

    region, forest_class, _ = slots
    if region.size:
        source = (slice(None), *slots)
        area[source], born, fire, mortality = _renew(
            area[source], state.rf_W_forest.values[source], state.rf_F_forest.values[source],
            cohort_losses, layout.renewal_fraction)
        group = (slice(None), region, forest_class)
        np.add.at(renewed, group, born)
        np.add.at(attributed_fire, group, fire)
        np.add.at(attributed_mortality, group, mortality)
    area[..., birth_index] += renewed
    return renewed, attributed_fire, attributed_mortality
