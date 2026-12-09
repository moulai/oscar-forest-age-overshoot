"""Summarize paired temperature and carbon responses."""

from __future__ import annotations

import numpy as np

def describe(values):
    a=np.asarray(values,dtype=float)
    a=a[np.isfinite(a)]
    if not a.size:return dict(n=0,mean=None,median=None,q05=None,q95=None)
    q=np.quantile(a,[.05,.5,.95])
    return dict(n=int(a.size),mean=float(a.mean()),median=float(q[1]),q05=float(q[0]),q95=float(q[2]),
        positive_fraction=float((a>0).mean()),negative_fraction=float((a<0).mean()),zero_fraction=float((a==0).mean()))

def last_max_year(values,years):
    return years[len(years)-1-np.argmax(values[::-1],axis=0)]

def outcomes(temperature,years):
    """Use unchanged annual-window and return definitions; undefined r stays NaN."""
    temperature=np.asarray(temperature,dtype=float)
    above=temperature>1.5
    ever=above.any(axis=0)
    p=last_max_year(temperature,years)
    last_above=np.where(above,np.arange(len(years))[:,None],-1).max(axis=0)
    returned=ever&(last_above<len(years)-1)
    r=np.full(temperature.shape[1],np.nan)
    r[returned]=years[last_above[returned]+1]
    future=years>=2023
    state=np.where(~ever,"no_observed_overshoot",np.where(returned,"returned_by_2099","not_returned_by_2099"))
    return dict(window_max_K=temperature.max(axis=0),window_max_year=p,
        resolved_overshoot_peak=ever&(p>years[0])&(p<years[-1]),
        return_year=r,state=state,left_truncated_upcrossing=above[0],
        N77_years=above[future].sum(axis=0),B77_Kyr=np.maximum(temperature[future]-1.5,0).sum(axis=0),
        T2099_K=temperature[-1])

def total(data):
    dims=[d for d in data.dims if d not in ("year","config")]
    return data.sum(dims) if dims else data

def return_goal(dose,reference):
    eligible=np.isfinite(reference["return_year"])
    no_overshoot=dose["state"]=="no_observed_overshoot"
    no_later=np.isfinite(dose["return_year"])&(dose["return_year"]<=reference["return_year"])
    goal=np.where(eligible,no_overshoot|no_later,np.nan)
    labels=np.full(len(eligible),"not_applicable_reference_no_return",dtype=object)
    labels[eligible&no_overshoot]="overshoot_eliminated"
    labels[eligible&~no_overshoot&no_later]="returned_no_later"
    labels[eligible&np.isfinite(dose["return_year"])&~no_later]="returned_later"
    labels[eligible&(dose["state"]=="not_returned_by_2099")]="not_returned_by_2099"
    return eligible,goal,labels
