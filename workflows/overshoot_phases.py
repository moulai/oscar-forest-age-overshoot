"""Define overshoot endpoints and phase windows."""

from __future__ import annotations

import numpy as np

SCENARIOS = ('H', 'HL', 'M', 'VL', 'LN')

STAGES = ('before_upcrossing', 'upcrossing_to_maximum',
          'post_peak_before_return', 'after_return_to_2099')

STATES = ('never_above', 'exceeded_returned', 'exceeded_still_above')

THRESHOLD_K = 1.5

def require(ok, message):
    if not ok:
        raise ValueError(message)

def describe(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, mean=None, q05=None, median=None, q95=None,
                    negative=0, zero=0, positive=0)
    q = np.quantile(values, [.05, .5, .95])
    return dict(n=len(values), mean=values.mean(), q05=q[0], median=q[1], q95=q[2],
                min=values.min(), max=values.max(), negative=(values < 0).sum(),
                zero=(values == 0).sum(), positive=(values > 0).sum())

def endpoints(temperature, years):
    above = temperature > THRESHOLD_K
    peak = float(temperature.max())
    pi = int(np.flatnonzero(temperature == peak)[-1])
    any_above = bool(above.any())
    resolved = any_above and 0 < pi < len(years) - 1
    if not any_above:
        state, u, r = 'never_above', np.nan, np.nan
    else:
        u = int(years[np.flatnonzero(above)[0]])
        if above[-1]:
            state, r = 'exceeded_still_above', np.nan
        else:
            state = 'exceeded_returned'
            r = int(years[np.flatnonzero(above)[-1] + 1])
    return dict(window_max_K=peak, window_max_year=int(years[pi]),
                resolved_overshoot_peak=resolved,
                maximum_at_left_endpoint=pi == 0,
                maximum_at_right_endpoint=pi == len(years) - 1,
                state=state, upcrossing_year=u, return_year=r,
                upcrossing_left_truncated=bool(above[0]),
                return_right_censored=state == 'exceeded_still_above',
                exceedance_years_77=int(above[1:].sum()),
                burden_77_Kyr=float(np.maximum(temperature[1:] - THRESHOLD_K, 0).sum()),
                T2099_K=float(temperature[-1]))

def stage_masks(on_endpoint, future_years):
    u = on_endpoint['upcrossing_year']
    p = on_endpoint['window_max_year']
    r = on_endpoint['return_year']
    masks = [np.zeros(len(future_years), bool) for _ in STAGES]
    supports = ['not_applicable'] * 4
    if not np.isfinite(u):
        masks[0][:] = True
        supports[0] = 'upcrossing_unobserved_to_2099'
    else:
        masks[0] = future_years < u
        supports[0] = ('left_truncated_empty' if on_endpoint['upcrossing_left_truncated']
                       else 'observed_complete')
        if not on_endpoint['resolved_overshoot_peak']:
            masks[1] = future_years >= u
            supports[1] = 'maximum_unresolved_observed_part'
        else:
            masks[1] = (future_years >= u) & (future_years <= p)
            supports[1] = ('left_truncated' if on_endpoint['upcrossing_left_truncated']
                           else 'observed_complete')
            if np.isfinite(r):
                masks[2] = (future_years > p) & (future_years < r)
                supports[2] = 'observed_complete'
                masks[3] = future_years >= r
                supports[3] = 'observed_to_window_end'
            else:
                masks[2] = future_years > p
                supports[2] = 'return_censored_observed_part'
    require(np.array_equal(np.stack(masks).sum(axis=0), np.ones(len(future_years))),
            'Observed stage masks must partition all future annual intervals')
    return masks, supports
