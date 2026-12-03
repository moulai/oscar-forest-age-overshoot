"""Run birth-selective responses or maintenance sensitivity in VL and LN.

00 and 11 reuse the baseline futures. Each maintenance level is applied
through spin-up, its own history and the future for every cohort.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"

import numpy as np
import xarray as xr

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from workflows.run_records import (
    now,digest,identity,write_json,local,merge_stream)
from workflows.prepare_own_history_sources import (
    DESTINATION as BASE_PLAN, SCHEMA as BASE_SCHEMA)
from workflows.prepare_regional_forest_age_inputs import WOOD_MAINTENANCE_SENSITIVITIES as MAINTENANCE
from oscar._core._model._modules.self_coupled_age_production import SelfCoupledAgeProduction

SCHEMA="matched-cmip7-own-history-birth-source-age-response-v3"
SENSITIVITY_SCHEMA="matched-cmip7-own-history-wood-maintenance-v2"
SCENARIOS=("VL","LN")
SELECTORS=("10","01")
ARM_NAMES={"10":"existing_only","01":"post2022_only", **{name:name for name in MAINTENANCE}}
DEFAULT_OUTPUT=ROOT/"outputs/age_module/birth_source_age_response"
SENSITIVITY_OUTPUT=ROOT/"outputs/age_module/wood_maintenance_sensitivity"
CUTOFF=2022.
PRODUCTS=("annual_summary.nc","detailed_age_annual.nc","final_state.nc","parameters.nc")


class SourceSelectedProduction:
    """Use the original W/F evaluator only for a fixed actual birth source."""
    def __init__(self,kernel,births,selector):
        if selector not in SELECTORS:
            raise ValueError("A partial selector must be 10 or 01")
        self.kernel=kernel
        self.region_id=kernel.region_id
        self.mask=(np.asarray(births)<=CUTOFF if selector=="10"
                   else np.asarray(births)>CUTOFF)

    def factors(self,age,*,member_ids):
        values=self.kernel.factors(age,member_ids=member_ids)
        if values.shape[-1]!=len(self.mask):
            raise ValueError("Birth slots differ from the fixed source selector")
        result=values.copy()
        result[...,~self.mask]=1.
        return result


def selected_production(kernels,births,selector):
    """Preserve exact original full-on/off branches; wrap only the partials."""
    if selector=="00":
        return None
    if kernels is None:
        raise ValueError("An enabled source requires the original age evaluators")
    if selector=="11":
        return kernels
    if selector in MAINTENANCE:
        if (not isinstance(kernels, SelfCoupledAgeProduction)
                or kernels.wood_maintenance_load != MAINTENANCE[selector]
                or kernels.birth_cutoff is not None or kernels.future_wood_maintenance_load is not None):
            raise ValueError("Maintenance must match the inherited all-cohort production kernel")
        return kernels
    if isinstance(kernels, SelfCoupledAgeProduction):
        if selector in SELECTORS:
            return replace(kernels, birth_cutoff=CUTOFF,
                           existing_enabled=selector=="10", future_enabled=selector=="01")
    if selector not in SELECTORS:
        raise ValueError("Unknown birth-source selector")
    return tuple(SourceSelectedProduction(k,births,selector) for k in kernels)


def source_versions():
    names=("run_birth_source_age_response.py","analyze_birth_source_age_response.py",
           "run_records.py","netcdf_diagnostics.py",
           "prepare_regional_forest_age_inputs.py","run_regional_forest_age_future.py",
           "ensemble_statistics.py","prepare_own_history_sources.py",
           "integrate_cohorts.py","main_age_process_support.py","analyze_wood_maintenance_sensitivity.py",
           "analyze_history_consistent_age_response.py")
    return {name:digest(ROOT/"workflows"/name) for name in names}


def prepare(args):
    from workflows import run_regional_forest_age_future as future
    base=json.loads(BASE_PLAN.read_text())
    if base.get("schema")!=BASE_SCHEMA:
        raise RuntimeError("Own-history matched futures must be published first")
    ids=base["source_config"]
    if len(ids)!=500 or len(set(ids))!=500:
        raise RuntimeError("The original ordered 500 are required")
    schema = SENSITIVITY_SCHEMA if args.maintenance_sensitivity else SCHEMA
    selectors = tuple(MAINTENANCE) if args.maintenance_sensitivity else SELECTORS
    histories=dict(base["histories"])
    for role in ("reference", "comparison"):
        old=histories[role]
        current=future.history_report(old["arm"],"emissions")
        if current["run_identity"]!=old["run_identity"] or current["source_config"]!=ids:
            raise RuntimeError("The baseline plan does not match the current original histories")
    if args.maintenance_sensitivity:
        for selector, maintenance in MAINTENANCE.items():
            arm=f"H1_{selector}"
            report=future.history_report(arm,"emissions")
            if report["source_config"]!=ids or report["configuration"].get("wood_maintenance_load")!=maintenance:
                raise RuntimeError(f"The matching 500-member {arm} history is required")
            histories[selector]=dict(arm=arm,path=local(future.history_directory(arm,"emissions")),
                configuration=report["configuration"],code_commit=report["code_commit"],
                run_identity=report["run_identity"])
    baselines=[];cells=[]
    for bg in SCENARIOS:
        original=next(c for c in base["cells"] if c["scenario"]==bg)
        paths={"00":original["reference_off"],"11":original["comparison_on"]}
        reports={}
        for mode,path in paths.items():
            report=json.loads((ROOT/path/"report.json").read_text())
            role="comparison" if mode=="11" else "reference"
            if report.get("status")!="passed_future" or report.get("members")!=500:
                raise RuntimeError("A reusable baseline is incomplete: "+bg+"/"+mode)
            if report["configuration"]["history_run_identity"]!=base["histories"][role]["run_identity"]:
                raise RuntimeError("A reusable baseline does not continue its specified history")
            with xr.open_dataset(ROOT/path/"annual_summary.nc") as annual:
                if annual.source_config.values.tolist()!=ids:
                    raise RuntimeError("A reusable baseline changed member order")
            reports[mode]=report
        if (reports["11"]["run_identity"]!=original["comparison_on_identity"]
                or reports["00"]["run_identity"]!=original["reference_off_identity"]):
            raise RuntimeError("A completed own-history future identity changed")
        baselines.append(dict(scenario=bg,paths=paths,
            run_identities={m:r["run_identity"] for m,r in reports.items()}))
        for selector in selectors:
            role=selector if args.maintenance_sensitivity else ("reference" if selector=="01" else "comparison")
            history=histories[role]
            cells.append(dict(scenario=bg,selector=selector,arm=ARM_NAMES[selector],
                history_role=role,history_arm=history["arm"],history_directory=history["path"],
                history_run_identity=history["run_identity"],
                wood_maintenance_load=history["configuration"].get("wood_maintenance_load"),
                output=local(args.output_root/bg/ARM_NAMES[selector]),
                forcing=original["forcing"],forcing_sha256=original["forcing_sha256"],
                requests=original["requests"],requests_sha256=original["requests_sha256"],
                inherited_land_driver_treatment=original["inherited_land_driver_treatment"]))
    selector_definition={"10":"Continue H1; respond only in cohorts born through 2022",
                         "01":"Continue H0; respond only in cohorts born after 2022",
                         "00":"Reuse full production-off from H0", "11":"Reuse full production-on from H1"}
    selector_definition.update({key: f"Continue H1_{key}; use m={value} for every cohort throughout"
                                for key, value in MAINTENANCE.items() if key in selectors})
    family = ("Own-history wood maintenance in matched VL/LN" if args.maintenance_sensitivity
              else "Matched VL/LN CMIP7 with own-history birth-source production rules")
    plan=dict(schema=schema,comparison_family=family,
        scenarios=list(SCENARIOS),selectors=list(selectors),members_per_arm=500,source_config=ids,
        ordered_source_ids_sha256=identity(ids),anchor_year=2022,end_year=2099,
        histories=histories,
        parent_plan_identity=base["plan_identity"],output_root=local(args.output_root),
        solver=base["solver"],
        selector_definition=selector_definition,
        primary_rule="Tracked primary forest follows its birth rule; unaged primary uses unity",
        baselines=baselines,cells=cells,source_versions=source_versions())
    if not args.maintenance_sensitivity:
        plan["birth_source_cutoff"]=CUTOFF
    plan["plan_identity"]=identity(plan)
    plan["prepared_at_utc"]=now()
    path=args.output_root/"PLAN.json"
    if path.exists():
        if json.loads(path.read_text()).get("plan_identity")!=plan["plan_identity"]:
            raise FileExistsError("Refusing to replace a different source-intervention plan")
        print(json.dumps(dict(status="already_prepared_not_run",plan=local(path),plan_identity=plan["plan_identity"])))
        return
    write_json(path,plan)
    print(json.dumps(dict(status="prepared_not_run",plan=local(path),plan_identity=plan["plan_identity"],
                          new_scientific_arms=len(cells),member_trajectories=500*len(cells))))


def load_plan(path):
    p=json.loads(path.read_text())
    choices={SCHEMA:list(SELECTORS),SENSITIVITY_SCHEMA:list(MAINTENANCE)}
    if p.get("schema") not in choices or p.get("scenarios")!=list(SCENARIOS) or p.get("selectors")!=choices[p["schema"]]:
        raise RuntimeError("Unexpected matched VL/LN intervention plan")
    if p.get("source_versions")!=source_versions():
        raise RuntimeError("Prepared implementation changed; do not silently run a different source")
    if p.get("members_per_arm")!=500 or len(p["source_config"])!=500:
        raise RuntimeError("Original 500 members are required")
    return p


def interface_check(args):
    """Use actual first-ten curves; no model interval or scientific run."""
    from workflows import run_regional_forest_age_future as future
    from workflows.prepare_regional_forest_age_inputs import load_runtime_inputs
    _,layout,kernels,_=load_runtime_inputs(future.INPUTS,births=(2021.5,2022.5),
        tau_years=future.TAU_YEARS,age_enabled=True,member_slice=slice(0,10))
    ages=np.maximum(2022.25-np.asarray(layout.births),0.)
    if selected_production(kernels,layout.births,"11") is not kernels or selected_production(kernels,layout.births,"00") is not None:
        raise RuntimeError("Full on/off branches changed")
    checked=[]
    for mode in SELECTORS:
        selected=selected_production(kernels,layout.births,mode)
        if isinstance(kernels, SelfCoupledAgeProduction):
            if selected.birth_cutoff != CUTOFF or selected.existing_enabled == selected.future_enabled:
                raise RuntimeError("Using the wrong source selector")
            checked.append(mode)
            continue
        for original,wrapped in zip(kernels,selected):
            raw=original.factors(ages,member_ids=layout.parameter_ids)
            actual=wrapped.factors(ages,member_ids=layout.parameter_ids)
            if (actual.shape!=raw.shape or wrapped.region_id!=original.region_id
                    or not np.array_equal(actual[...,wrapped.mask],raw[...,wrapped.mask])
                    or not np.all(actual[...,~wrapped.mask]==1.)):
                raise RuntimeError("Source selection changed an enabled value or failed to mask")
        checked.append(mode)
    record=dict(schema=SCHEMA,status="interface_passed_no_model_integration",checked_selectors=checked,
        regions=len(layout.regions),members=np.asarray(layout.parameter_ids).tolist(),birth_slots=len(layout.births),
        source_cutoff=CUTOFF,first_future_birth=float(np.asarray(layout.births)[np.asarray(layout.births)>CUTOFF].min()),
        solver_intervals_executed=0,original_on_off_branches_preserved=True,source_versions=source_versions())
    write_json(args.output_root/"selector_interface_check.json",record)
    print(json.dumps(record))


def worker(args):
    from workflows import run_regional_forest_age_future as future
    from workflows.netcdf_diagnostics import netcdf
    from workflows.integrate_cohorts import integrate, load_batch
    from workflows.run_regional_forest_age import diagnostics
    plan=load_plan(args.plan)
    cell=next(c for c in plan["cells"] if c["scenario"]==args.scenario and c["selector"]==args.selector)
    selection=slice(args.member_start,args.member_stop);ids=plan["source_config"][selection]
    history=plan["histories"][cell["history_role"]]
    if future.history_report(history["arm"],"emissions")["run_identity"]!=history["run_identity"]:
        raise RuntimeError("The arm's inherited historical state changed")
    state,parameters,forcing,layout,kernels=load_batch(plan,cell,selection)
    selected=selected_production(kernels,layout.births,args.selector)
    out=args.batch_output;out.mkdir(parents=True,exist_ok=False)
    run_id=identity(dict(plan_identity=plan["plan_identity"],scenario=args.scenario,selector=args.selector))
    report=dict(schema=plan["schema"],status="running",run_identity=run_id,plan_identity=plan["plan_identity"],
        scenario=args.scenario,selector=args.selector,member_start=args.member_start,member_stop=args.member_stop,
        source_config=ids,history_arm=cell["history_arm"],history_directory=cell["history_directory"],
        history_run_identity=history["run_identity"],wood_maintenance_load=cell["wood_maintenance_load"],
        source_versions=source_versions())
    write_json(out/"status.json",report)
    started=time.perf_counter()
    annual_all,final,native,detailed=integrate(state,parameters,forcing,layout,selected,keep_anchor=True)
    if int(final.year)!=2099 or not np.array_equal(annual_all.year, np.arange(2022,2100)):
        raise RuntimeError("Future did not reach complete annual support through 2099")
    budget=diagnostics(state,final,annual_all)
    solved=future.assert_solved_atmosphere(annual_all,forcing)
    annual=annual_all.sel(year=slice(2023,2099))
    disabled={"10":"post2022","01":"existing"}.get(args.selector)
    if disabled is not None:
        masked = detailed.direct_NPP_by_birth_origin_PgC_yr.sel(production_origin=disabled)
        if np.any(masked.values != 0.):
            raise RuntimeError("A disabled source recorded a nonzero consumed multiplier effect")
    attrs=dict(run_identity=run_id,family=plan["schema"],scenario=args.scenario,selector=args.selector,
        arm=ARM_NAMES[args.selector],history_arm=cell["history_arm"],
        history_run_identity=history["run_identity"],plan_identity=plan["plan_identity"],
        production_rule=plan["selector_definition"][args.selector],
        history_policy="area_proportional",harvest_contract="secondary_gross_agb_request_proportional",
        time_convention="Native annual means 2023–2099; own annual 2022 history anchor for analysis")
    if plan["schema"]==SCHEMA:
        attrs["birth_source_cutoff"]=CUTOFF
    if cell["wood_maintenance_load"] is not None:
        attrs["wood_maintenance_load"]=cell["wood_maintenance_load"]
    for dataset,name in zip((annual,detailed,final,parameters),PRODUCTS):
        dataset.attrs.update(attrs)
        netcdf(dataset,out/name)
    report.update(status="complete",members=len(ids),native_step_count=native.sizes["step"],
        masked_direct_disabled_source=disabled,
        diagnostics=budget,solved_atmosphere=solved,elapsed_seconds=time.perf_counter()-started)
    write_json(out/"report.json",future.plain(report));write_json(out/"status.json",future.plain(report))


def director(args):
    plan=load_plan(args.plan)
    output=ROOT/plan["output_root"]
    staging=ROOT/".runtime/birth_source_age_response"/plan["plan_identity"][:16]
    staging.mkdir(parents=True,exist_ok=args.resume)
    lock=output/".run.lock";fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    receipt=output/"execution_manifest.json"
    execution=dict(schema=plan["schema"],status="running",started_at_utc=now(),plan_identity=plan["plan_identity"],
        jobs=args.jobs,batch_size=10,new_scientific_arms=len(plan["cells"]),completed_batches=[],completed_member_trajectories=0)
    passed = "passed_birth_source_response" if plan["schema"]==SCHEMA else "passed_wood_maintenance_sensitivity"
    try:
        active=[]
        for cell in plan["cells"]:
            target=ROOT/cell["output"]
            if target.exists():
                r=json.loads((target/"report.json").read_text())
                if not args.resume or r.get("status")!=passed or r.get("plan_identity")!=plan["plan_identity"]:
                    raise FileExistsError("A scientific arm already exists: "+str(target))
            else:active.append((cell["scenario"],cell["selector"]))
        write_json(receipt,execution)
        jobs=[(bg,mode,i,i+10) for i in range(0,500,10) for bg,mode in active]

        def launch(job):
            bg,mode,first,last=job;key=bg+"_"+mode
            out=staging/key/"batches"/f"{first:03d}_{last:03d}"
            if out.exists():
                previous=json.loads((out/"status.json").read_text()) if (out/"status.json").exists() else {}
                if not args.resume or previous.get("plan_identity") not in (None,plan["plan_identity"]):
                    raise RuntimeError("An unknown staging batch already exists")
                if previous.get("status")=="complete":return job
                out.rename(out.with_name(out.name+".attempt-"+now().replace(":","")))
            log=staging/"launch"/f"{key}_{first:03d}_{last:03d}.log";log.parent.mkdir(parents=True,exist_ok=True)
            command=[sys.executable,"-u","-B",str(Path(__file__).resolve()),"--worker","--plan",str(args.plan),
                "--scenario",bg,"--selector",mode,"--member-start",str(first),"--member-stop",str(last),"--batch-output",str(out)]
            with log.open("w") as stream:
                result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONPATH=str(ROOT)))
            if result.returncode:raise RuntimeError("Failed source-selective batch; see "+str(log))
            return job

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for result in as_completed([pool.submit(launch,j) for j in jobs]):
                bg,mode,first,last=result.result()
                execution["completed_batches"].append(dict(scenario=bg,selector=mode,first=first,last=last))
                write_json(receipt,execution)
        for cell in plan["cells"]:
            bg,mode=cell["scenario"],cell["selector"]
            if (bg,mode) not in active:continue
            directories=[staging/(bg+"_"+mode)/"batches"/f"{i:03d}_{i+10:03d}" for i in range(0,500,10)]
            reports=[json.loads((p/"report.json").read_text()) for p in directories]
            history_identity=plan["histories"][cell["history_role"]]["run_identity"]
            if any(r.get("status")!="complete" or r.get("native_step_count")!=154
                   or r.get("plan_identity")!=plan["plan_identity"] or r.get("history_run_identity")!=history_identity
                   or r.get("wood_maintenance_load")!=cell["wood_maintenance_load"]
                   for r in reports):
                raise RuntimeError("Cannot publish an incomplete source-selective arm")
            target=ROOT/cell["output"];target.parent.mkdir(parents=True,exist_ok=True)
            pending=target.with_name("."+target.name+".publishing");pending.mkdir(exist_ok=False)
            for name in PRODUCTS:
                merge_stream([p/name for p in directories],pending/name,plan["source_config"],
                    dict(run_identity=reports[0]["run_identity"],original_member_count=500))
            report=dict(schema=plan["schema"],status=passed,scenario=bg,selector=mode,
                arm=ARM_NAMES[mode],members=500,source_config=plan["source_config"],
                run_identity=reports[0]["run_identity"],plan_identity=plan["plan_identity"],
                history_run_identity=history_identity,history_arm=cell["history_arm"],
                history_directory=cell["history_directory"],wood_maintenance_load=cell["wood_maintenance_load"],
                configuration=plan["solver"],
                source=cell,source_versions=plan["source_versions"],native_step_count=154,batches=reports,
                completed_at_utc=now(),products={n:dict(size_bytes=(pending/n).stat().st_size) for n in PRODUCTS})
            write_json(pending/"report.json",report);write_json(pending/"status.json",report)
            pending.replace(target);shutil.rmtree(staging/(bg+"_"+mode))
        analysis=output/"analysis"
        script = ("analyze_birth_source_age_response.py" if plan["schema"]==SCHEMA
                  else "analyze_wood_maintenance_sensitivity.py")
        subprocess.run([sys.executable,"-B",str(ROOT/"workflows"/script),
                        "--plan",str(args.plan),"--output",str(analysis)],cwd=ROOT,check=True)
        for name in plan["source_versions"]:shutil.copyfile(ROOT/"workflows"/name,output/(Path(name).stem+"_source_used.py"))
        execution.update(status="complete",completed_at_utc=now(),completed_member_trajectories=500*len(plan["cells"]),
            completed_arms=[dict(scenario=c["scenario"],selector=c["selector"]) for c in plan["cells"]],
            reused_baselines=plan["baselines"],analysis=local(analysis),
            staging_policy="Successful duplicate batches removed; distinct scientific arms retained")
        write_json(receipt,execution);shutil.rmtree(staging)
    except BaseException as error:
        execution.update(status="failed",error=type(error).__name__+": "+str(error));write_json(receipt,execution)
        raise
    finally:lock.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument("--prepare",action="store_true")
    a.add_argument("--interface-check",action="store_true",help="Real multiplier interface only; no model integration")
    a.add_argument("--run",action="store_true")
    a.add_argument("--worker",action="store_true")
    p.add_argument("--maintenance-sensitivity",action="store_true")
    p.add_argument("--output-root",type=Path)
    p.add_argument("--plan",type=Path)
    p.add_argument("--jobs",type=int,default=200)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--scenario",choices=SCENARIOS)
    p.add_argument("--selector",choices=tuple(ARM_NAMES))
    p.add_argument("--member-start",type=int,default=0)
    p.add_argument("--member-stop",type=int,default=10)
    p.add_argument("--batch-output",type=Path)
    args=p.parse_args()
    default = SENSITIVITY_OUTPUT if args.maintenance_sensitivity else DEFAULT_OUTPUT
    args.output_root=(args.output_root or default).resolve();local(args.output_root)
    args.plan=(args.plan or args.output_root/"PLAN.json").resolve()
    if args.prepare:prepare(args)
    elif args.interface_check:interface_check(args)
    elif args.worker:
        if args.scenario is None or args.selector is None or args.batch_output is None or args.member_stop-args.member_start!=10 or args.member_start not in range(0,500,10):
            p.error("Each worker retains one original consecutive batch of ten")
        args.batch_output=args.batch_output.resolve();local(args.batch_output)
        try:worker(args)
        except BaseException as error:
            path=args.batch_output/"status.json"
            if path.exists():
                r=json.loads(path.read_text());r.update(status="failed",error=type(error).__name__+": "+str(error));write_json(path,r)
            raise
    else:
        if not 1<=args.jobs<=200:p.error("Use 1--200 single-thread workers with unchanged batches of ten")
        director(args)


if __name__=="__main__":main()
