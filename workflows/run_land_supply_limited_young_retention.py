"""Matched VL/LN young-parcel cancellation with explicit land-service limits."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import numpy as np
import xarray as xr
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workflows.run_records import write_json, identity, digest, local
from workflows.integrate_cohorts import load_batch
from workflows.merge_member_batches import merge_batch_chunks
from workflows.netcdf_diagnostics import netcdf
from workflows.land_supply_limited_young_protection import SupplyLimitedProtection
from workflows.prepare_own_history_sources import DESTINATION as BASE, SCHEMA as BASE_SCHEMA

OUT = ROOT / "outputs/age_module/land_supply_limited_young_retention"
SCHEMA = "own-history-land-supply-limited-young-secondary-protection-v3"
SCENARIOS = ("VL", "LN")
PROTECTION = (
    ("H1", "comparison", "on", (10, 20, 30, 40)),
    ("H0", "reference", "off", (40,)),
)


def now():
    return datetime.now(timezone.utc).isoformat()


def versions():
    names = ["workflows/run_land_supply_limited_young_retention.py", "workflows/nontransferred_young_protection.py",
             "workflows/land_supply_limited_young_protection.py",
             "workflows/integrate_cohorts.py", "workflows/main_age_process_support.py",
             "workflows/prepare_own_history_sources.py",
             "workflows/merge_member_batches.py",
             "oscar/_core/_model/_modules/regional_forest_age.py"]
    return {n: digest(ROOT/n) for n in names}


def prepare():
    from workflows import run_regional_forest_age_future as future
    base = json.loads(BASE.read_text())
    if base.get("schema") != BASE_SCHEMA:
        raise RuntimeError("Own-history matched futures must be published first")
    histories = base["histories"]
    for arm, role, _, _ in PROTECTION:
        current = future.history_report(arm, "emissions")
        if (current["run_identity"] != histories[role]["run_identity"]
                or current["source_config"] != base["source_config"]):
            raise RuntimeError(f"The baseline plan does not match the current {arm} history")
    cells = []
    for bg in SCENARIOS:
        source = next(x for x in base["cells"] if x["scenario"] == bg)
        for arm, role, production, cutoffs in PROTECTION:
            history = histories[role]
            key = f"{role}_{production}"
            baseline = source[key]
            directory = ROOT / baseline
            report = json.loads((directory / "report.json").read_text())
            if (report.get("status") != "passed_future" or report.get("members") != 500
                    or report["run_identity"] != source[f"{key}_identity"]
                    or report["configuration"]["history_run_identity"] != history["run_identity"]
                    or not (directory / "detailed_age_annual.nc").is_file()):
                raise RuntimeError(f"The complete matched {bg} {arm} baseline and age detail are required")
            for cutoff in cutoffs:
                name = f"protect_under_{cutoff}"
                prefix, output = (bg, OUT / bg) if arm == "H1" else (f"{bg}_{arm}", OUT / bg / arm)
                cell = dict(cell=f"{prefix}_{name}", scenario=bg, cutoff_years=cutoff,
                    production=production, forcing=source["forcing"], requests=source["requests"],
                    history_role=role, history_arm=arm, history_directory=history["path"],
                    history_run_identity=history["run_identity"],
                    wood_maintenance_load=history["configuration"]["wood_maintenance_load"],
                    baseline=baseline, baseline_run_identity=report["run_identity"],
                    output=local(output / name))
                if arm == "H1":
                    cell["baseline_on"] = baseline
                cells.append(cell)
    p = dict(schema=SCHEMA, status="prepared_not_run", cells=cells,
        source_config=base["source_config"], ordered_source_ids_sha256=identity(base["source_config"]),
        members_per_cell=500, planned_new_scientific_configurations=len(cells),
        histories=histories,
        base_plan=local(BASE), base_plan_identity=base["plan_identity"],
        solver=base["solver"], anchor_year=2022, end_year=2099, batch_size=10,
        source_versions=versions(), strategy="supply_limited_requests_then_young_parcel_cancellation_no_refill",
        scope="Actual age<cutoff in secdf conversion to every destination and secondary standing harvest; no invented primary age; no replacement of cancelled parcels",
        proposal_order="Original joint conversions first; original standing Q proposal on their reserved opening stocks; then cancel both protected portions",
        services="All original same-source nonforest gross requests share alpha=min(1,opening_area/sum_original_requests); conversions and that source harvest pooled; includes reduced forest establishment; actual land and wood services differ from baseline",
        land_constraint="Original requests remain unchanged as reference; nonforest actual activities have explicit uniform supply limitation with unmet service by source/destination; primary forest activities never increase; a remaining source constraint is retained by original ID",
        output="Ordinary annual climate/carbon, complete final state/parameters, annual detailed age and activity accounting including original/actual/unmet nonforest gross events and Q; no detailed native-step age cube",
        output_root=local(OUT))
    p["plan_identity"] = identity(p)
    if (OUT/"PLAN.json").exists():
        if json.loads((OUT/"PLAN.json").read_text())["plan_identity"] != p["plan_identity"]:
            raise FileExistsError("The existing retention plan uses a different scientific configuration")
        return
    p["prepared_at_utc"] = now()
    OUT.mkdir(parents=True, exist_ok=True); write_json(OUT/"PLAN.json", p)
    print(json.dumps(dict(status="prepared_not_run", plan_identity=p["plan_identity"], cells=len(cells))))


def load_plan(path):
    p = json.loads(path.read_text())
    expected = {(bg, arm, production, cutoff) for bg in SCENARIOS
                for arm, _, production, cutoffs in PROTECTION for cutoff in cutoffs}
    actual = {(cell["scenario"], cell["history_arm"], cell["production"], cell["cutoff_years"])
              for cell in p["cells"]} if p.get("schema") == SCHEMA else set()
    if actual != expected or len(p["cells"]) != len(expected) or p["members_per_cell"] != 500:
        raise RuntimeError("Expected the ten VL/LN production-mode and cutoff combinations")
    if p["source_versions"] != versions():
        raise RuntimeError("Prepared implementation identity changed")
    return p


def worker(args):
    from workflows.run_regional_forest_age import SUMMARIES, diagnostics
    from workflows import run_regional_forest_age_future as future
    from workflows.main_age_process_support import DetailedAgeObserver
    from oscar._core._model._modules.regional_forest_age_diagnostics import AGE_EXCHANGES, HARVEST_EXCHANGES
    from oscar._core._model._modules.regional_forest_secondary_carbon import SEC_EXCHANGES, PROJECTION
    from oscar._core._model._modules.regional_forest_age_reference import (
        SELF_COUPLED_NPP_EXCHANGES, RENEWAL_EXCHANGES, assemble_native_forest_age_model,
    )
    plan=load_plan(args.plan); cell=next(c for c in plan["cells"] if c["cell"]==args.cell)
    selection=slice(args.member_start,args.member_stop); args.batch_output.mkdir(parents=True,exist_ok=False)
    report=dict(status="running",cell=cell["cell"],plan_identity=plan["plan_identity"],
        history_run_identity=cell["history_run_identity"],production=cell["production"],started_at_utc=now())
    write_json(args.batch_output/"status.json",report); start=time.perf_counter()
    try:
        state,p,forcing,layout,kernels=load_batch(plan,cell,selection,age_on=cell["production"]=="on")
        policy=SupplyLimitedProtection(layout,cell["cutoff_years"]); observer=DetailedAgeObserver(layout)
        model=assemble_native_forest_age_model(layout,age_production=kernels,age_clock=None,
            secondary_agb_events=future.SECONDARY_HARVEST,harvest_projection=PROJECTION)
        keep=list(dict.fromkeys(list(SUMMARIES)+list(AGE_EXCHANGES)+list(HARVEST_EXCHANGES)+list(SEC_EXCHANGES)
            +["D_CO2","D_CH4","D_Tg","D_Td","D_Pg","D_Tl","r_Pl","D_Ebb_CH4"]))
        keep += [name for name in RENEWAL_EXCHANGES + SELF_COUPLED_NPP_EXCHANGES
                 if name in model._land_step.exchanges and name not in keep]
        try:
            policy.install(); observer.install()
            annual,final=model(state,p,forcing,dtype=np.float64,var_keep=keep,
                keep_prog=False,get_final=True,nt=2,adapt_nt=False,scheme="imex")
            _,detailed=observer.datasets()
        finally:
            observer.restore(); policy.restore()
        if int(final.year)!=2099: raise RuntimeError("Incomplete policy trajectory")
        budget=diagnostics(state,final,annual); solved=future.assert_solved_atmosphere(annual,forcing)
        annual=annual.sel(year=slice(2023,2099)); annual["D_Eff"]=forcing.D_Eff.sel(year=annual.year)
        annual["D_Fland_net"]=annual.D_Fland-annual.D_Eluc
        annual.D_Fland_net.attrs.update(units="PgC yr-1",definition="D_Fland minus D_Eluc; complete native land, excluding permafrost")
        detailed=xr.merge([detailed,policy.dataset()],join="exact",compat="no_conflicts")
        run_id=identity(dict(plan_identity=plan["plan_identity"],cell=cell["cell"]))
        for ds in (annual,final,p,detailed):
            ds.attrs.update(schema=SCHEMA,run_identity=run_id,plan_identity=plan["plan_identity"],
                history_run_identity=cell["history_run_identity"],history_arm=cell["history_arm"],
                scenario=cell["scenario"],production=cell["production"],
                cutoff_years=cell["cutoff_years"],baseline=cell["baseline"],
                baseline_run_identity=cell["baseline_run_identity"],
                wood_maintenance_load=cell["wood_maintenance_load"])
        for ds,name in ((annual,"annual_summary.nc"),(final,"final_state.nc"),(p,"parameters.nc"),(detailed,"detailed_age_annual.nc")):
            netcdf(ds,args.batch_output/name)
        report.update(status="complete",members=10,source_config=plan["source_config"][selection],
            run_identity=run_id,diagnostics=budget,solved_atmosphere=solved,elapsed_seconds=time.perf_counter()-start,
            completed_at_utc=now())
        write_json(args.batch_output/"report.json",future.plain(report));write_json(args.batch_output/"status.json",future.plain(report))
    except BaseException as error:
        report.update(status="failed",error=type(error).__name__+": "+str(error));write_json(args.batch_output/"status.json",report);raise


def publish(job):
    plan,cell,stage=job; directories=[stage/cell["cell"]/f"{i:03d}_{i+10:03d}" for i in range(0,500,10)]
    reports=[json.loads((d/"report.json").read_text()) for d in directories]
    if any(r["status"]!="complete" or r["plan_identity"]!=plan["plan_identity"]
           or r["history_run_identity"]!=cell["history_run_identity"]
           or r["production"]!=cell["production"] for r in reports):
        raise RuntimeError("Incomplete or inconsistent policy members")
    target=ROOT/cell["output"];target.parent.mkdir(parents=True,exist_ok=True)
    pending=target.with_name("."+target.name+".publishing");pending.mkdir(exist_ok=False)
    for name in ("annual_summary.nc","final_state.nc","parameters.nc","detailed_age_annual.nc"):
        merge_batch_chunks([d/name for d in directories],pending/name,plan["source_config"],dict(original_member_count=500))
    report=dict(status="passed_supply_limited_young_protection",schema=SCHEMA,members=500,
        source_config=plan["source_config"],plan_identity=plan["plan_identity"],run_identity=reports[0]["run_identity"],
        configuration=cell,solver=plan["solver"],history_run_identity=cell["history_run_identity"],
        history_arm=cell["history_arm"],production=cell["production"],batches=reports,completed_at_utc=now())
    write_json(pending/"report.json",report);write_json(pending/"status.json",report);pending.replace(target)
    shutil.rmtree(stage/cell["cell"]);return cell["cell"]


def run(args):
    plan=load_plan(args.plan); stage=ROOT/".runtime/land_supply_limited_young_retention"/plan["plan_identity"][:16]
    lock=(OUT/".run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt=OUT/"execution_manifest.json"
    ex=dict(schema=SCHEMA,status="running",pid=os.getpid(),plan_identity=plan["plan_identity"],
        started_at_utc=now(),jobs=args.jobs,batch_size=10,completed_batches=[],failed_batches=[],active_batches=[],published_cells=[],completed_member_trajectories=0)
    active={};mutex=threading.Lock()
    try:
        write_json(receipt,ex)
        cells=plan["cells"]
        stage.mkdir(parents=True,exist_ok=args.resume);(stage/"logs").mkdir(exist_ok=args.resume)
        active_cells=[]
        for cell in cells:
            target=ROOT/cell["output"]
            if not target.exists():
                active_cells.append(cell)
                continue
            prior=json.loads((target/"report.json").read_text())
            if (not args.resume or prior["status"]!="passed_supply_limited_young_protection"
                    or prior["plan_identity"]!=plan["plan_identity"]):
                raise FileExistsError(f"A different retention result exists at {target}")
            ex["published_cells"].append(cell["cell"])
        def launch(job):
            c,i=job;key=c["cell"]+f"_{i:03d}";out=stage/c["cell"]/f"{i:03d}_{i+10:03d}"
            attempt=now().replace(":", "")
            log=stage/"logs"/(key+"."+attempt+".log")
            if out.exists():
                most_recent=out/"status.json"
                record=json.loads(most_recent.read_text()) if most_recent.exists() else {}
                if not args.resume or record.get("plan_identity") not in (None,plan["plan_identity"]):
                    raise FileExistsError(f"Unknown retention batch {out}")
                if record.get("status")=="complete" and record.get("source_config")==plan["source_config"][i:i+10]:
                    return dict(cell=c["cell"],first=i,returncode=0,reused=True)
                out.rename(out.with_name(out.name+".attempt-"+attempt))
            command=[sys.executable,"-u","-B",str(Path(__file__).resolve()),"--worker","--plan",str(args.plan),
                "--cell",c["cell"],"--member-start",str(i),"--member-stop",str(i+10),"--batch-output",str(out)]
            with log.open("w") as stream:
                p=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONHASHSEED="0",PYTHONPATH=str(ROOT)))
                with mutex:active[key]=dict(cell=c["cell"],first=i,pid=p.pid)
                code=p.wait()
            with mutex:active.pop(key,None)
            return dict(cell=c["cell"],first=i,returncode=code,log=local(log))
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pending={pool.submit(launch,(c,i)) for i in range(0,500,10) for c in active_cells}
            while pending:
                done,pending=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
                for f in done:
                    r=f.result();ex["failed_batches" if r["returncode"] else "completed_batches"].append(r)
                if ex["failed_batches"]:
                    ex["status"]="failed_workers_finishing"
                    for f in list(pending):
                        if f.cancel():pending.remove(f)
                with mutex:ex["active_batches"]=list(active.values())
                ex.update(heartbeat_at_utc=now(),completed_member_trajectories=10*len(ex["completed_batches"]));write_json(receipt,ex)
        if ex["failed_batches"]:raise RuntimeError("A policy batch failed; no automatic retry/fallback")
        ex.update(status="publishing",active_batches=[]);write_json(receipt,ex)
        with ProcessPoolExecutor(max_workers=4) as pool:
            pending={pool.submit(publish,(plan,c,stage)) for c in active_cells}
            while pending:
                done,pending=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
                for f in done:ex["published_cells"].append(f.result())
                ex["heartbeat_at_utc"]=now();write_json(receipt,ex)
        log_archive=stage.parent/("batch_logs_"+plan["plan_identity"][:16]+"_"+now().replace(":", ""))
        (stage/"logs").replace(log_archive);stage.rmdir()
        ex.update(status="complete",staging_removed=True,
                  completed_scientific_configurations=len(cells),completed_at_utc=now());write_json(receipt,ex)
    except BaseException as error:
        ex.update(status="failed",error=type(error).__name__+": "+str(error),failed_at_utc=now());write_json(receipt,ex);raise
    finally:lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);a=p.add_mutually_exclusive_group(required=True)
    a.add_argument("--prepare",action="store_true");a.add_argument("--run",action="store_true");a.add_argument("--worker",action="store_true")
    p.add_argument("--plan",type=Path,default=OUT/"PLAN.json");p.add_argument("--jobs",type=int,default=400)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--cell");p.add_argument("--member-start",type=int,default=0);p.add_argument("--member-stop",type=int,default=10);p.add_argument("--batch-output",type=Path)
    args=p.parse_args();args.plan=args.plan.resolve()
    if args.prepare:prepare()
    elif args.worker:
        if args.member_start not in range(0,500,10) or args.member_stop!=args.member_start+10 or args.batch_output is None:p.error("Retain an original consecutive batch of ten")
        args.batch_output=args.batch_output.resolve();local(args.batch_output);worker(args)
    else:
        if not 1<=args.jobs<=500:p.error("At most 500 single-thread workers")
        run(args)


if __name__=="__main__":main()
