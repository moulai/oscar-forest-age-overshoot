"""Run the cohort experiment matrix using the native runners."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workflows.prepare_regional_forest_age_inputs import (
    COHORT_RENEWAL_INPUTS, COHORT_RENEWAL_SCHEMA, WOOD_MAINTENANCE_SENSITIVITIES,
    cohort_renewal_manifest, cohort_wood_maintenance,
)

RESULTS = ROOT / "outputs/age_module"
INPUTS = COHORT_RENEWAL_INPUTS
MONITOR = RESULTS / "verification"
SCENARIOS = ("H", "HL", "M", "VL", "LN")
ARMS = {"H0": "off", "H1": "on"}
MAINTENANCE_HISTORIES = {f"H1_{name}": load for name, load in WOOD_MAINTENANCE_SENSITIVITIES.items()}
SPINUP_ARMS = {**ARMS, **dict.fromkeys(MAINTENANCE_HISTORIES, "on")}
ATMOSPHERES = ("emissions", "concentration")
BASE_RUNNER = "run_regional_forest_age_batches.py"
FUTURE_RUNNER = "run_regional_forest_age_future.py"
BIRTH_RUNNER = "run_birth_source_age_response.py"
RETENTION_RUNNER = "run_land_supply_limited_young_retention.py"
P1_RUNNER = "run_p1_source_age_redistribution.py"
LOCAL_RUNNER = "run_idealized_age_mechanism.py"
HISTORY_ARGUMENTS = ("--harvest-contract", "secondary_gross_agb_request_proportional",
                     "--secondary-carbon-inputs", INPUTS / "historical_requests")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


class Matrix:
    def __init__(self, workers, through, exact_arithmetic_alignment=False, historical_code_commit=None):
        self.workers = workers
        self.through = through
        self.exact_arithmetic_alignment = exact_arithmetic_alignment
        self.lock = Lock()
        self.commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        self.historical_commit = None
        if historical_code_commit is not None:
            self.historical_commit = subprocess.check_output(
                ["git", "rev-parse", "--verify", "--end-of-options", f"{historical_code_commit}^{{commit}}"],
                cwd=ROOT, text=True).strip()
        self.status_file = MONITOR / "status.json"
        self.previous = read(self.status_file)
        manifest = cohort_renewal_manifest(INPUTS)
        if manifest is None:
            raise ValueError("This matrix requires the natural-wood input bundle")
        self.input_identity = hashlib.sha256((INPUTS / "manifest.json").read_bytes()).hexdigest()
        self.default_maintenance = cohort_wood_maintenance(manifest)
        self.source_config = manifest["source_config"]
        self.record = dict(status="running", pid=os.getpid(), code_commit=self.commit,
                           production_model=COHORT_RENEWAL_SCHEMA, input_manifest_sha256=self.input_identity,
                           exact_arithmetic_alignment=exact_arithmetic_alignment, started_at_utc=now(),
                           model_workers=workers, active={}, completed=[],
                           design=dict(dynamic_spinup_arms=5, historical_configurations=7,
                                       baseline_futures=20, birth_source_futures=4, protection_futures=10,
                                       p1_futures=2, maintenance_futures=6, future_configurations=42,
                                       local_configurations=7, members_per_global_configuration=500))
        self.env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
            self.env[key] = "1"

    def save(self):
        temporary = self.status_file.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.record, indent=2) + "\n")
        temporary.replace(self.status_file)

    def check_previous_processes(self):
        for key in ("production_model", "input_manifest_sha256"):
            if key in self.previous and self.previous[key] != self.record[key]:
                raise ValueError(f"The previous matrix used a different {key}")
        if "code_commit" in self.previous:
            revisions = {self.commit, self.historical_commit} - {None}
            if self.previous["code_commit"] not in revisions:
                raise ValueError("The previous matrix used a different code_commit")
        for active in self.previous.get("active", {}).values():
            proc = Path("/proc") / str(active["pid"])
            try:
                command = (proc / "cmdline").read_bytes().split(b"\0")
            except FileNotFoundError:
                continue
            if os.fsencode(active["script"]) in command:
                raise RuntimeError(f"A prior matrix command is live (PID {active['pid']})")

        previous_history = self.previous.get("historical_code_commit")
        if self.historical_commit is None:
            if previous_history is not None:
                raise ValueError("Continue this matrix with its recorded --historical-code-commit")
            return
        if ((previous_history is None and self.previous.get("phase") != "historical")
                or self.historical_commit != (previous_history or self.previous.get("code_commit"))
                or any(self.previous.get(key) != self.record[key] for key in (
                    "production_model", "input_manifest_sha256", "exact_arithmetic_alignment"))):
            raise ValueError("The previous matrix does not match the declared history and run settings")
        supervisor = self.previous.get("historical_supervisor")
        if supervisor is None:
            supervisor = {key: self.previous.get(key) for key in ("pid", "code_commit", "started_at_utc")}
        if (supervisor.get("code_commit") != self.historical_commit
                or not isinstance(supervisor.get("pid"), int) or not supervisor.get("started_at_utc")):
            raise ValueError("The original historical supervisor identity is missing")
        self.record.update(historical_code_commit=self.historical_commit, historical_supervisor=supervisor,
                           continued_at_utc=self.record["started_at_utc"], started_at_utc=supervisor["started_at_utc"])

    def run(self, label, runner, *arguments):
        script = ROOT / "workflows" / runner
        command = [sys.executable, "-u", "-B", str(script), *map(str, arguments)]
        log = MONITOR / "logs" / f"{label}.{now().replace(':', '')}.log"
        env = self.env.copy()
        env["OSCAR_FOREST_PHASE"] = "historical" if label.startswith(("spinup_", "history_")) else "future"
        with log.open("w") as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            with self.lock:
                self.record["active"][label] = dict(pid=process.pid, script=str(script), log=str(log))
                self.save()
            code = process.wait()
        with self.lock:
            self.record["active"].pop(label)
            if code == 0:
                self.record["completed"].append(label)
            self.save()
        if code:
            raise RuntimeError(f"{label} exited {code}; see {log}")

    def verify_baseline_report(self, report, output, contract, commit, check_inputs):
        config = dict(production_model=COHORT_RENEWAL_SCHEMA, **contract)
        if (report.get("code_commit") != commit or not report.get("run_identity")
                or report.get("members") != 500
                or any(report.get("configuration", {}).get(key) != value for key, value in config.items())):
            raise RuntimeError(f"The recorded model, mode or source differs at {output}")
        if check_inputs and report.get("input_manifest", {}).get("sha256") != self.input_identity:
            raise RuntimeError(f"The recorded inputs differ at {output}")
        if config.get("phase") == "history":
            parent = read(Path(config["spinup_directory"]) / "report.json")
            if report.get("spinup_identity") != parent["run_identity"]:
                raise RuntimeError(f"The recorded spin-up differs at {output}")

    def accept_published_history(self, cases):
        from workflows.run_regional_forest_age_batches import PRODUCTS, SPINUP_PRODUCTS

        request_manifest = INPUTS / "historical_requests/manifest.json"
        request_identity = hashlib.sha256(request_manifest.read_bytes()).hexdigest()
        for label, output, expected, _, contract, _ in cases:
            report = read(output / "report.json")
            history = contract["phase"] == "history"
            products = PRODUCTS if history else SPINUP_PRODUCTS
            if (report.get("status") != expected or read(output / "status.json") != report
                    or not all((output / product).is_file() for product in products)):
                raise RuntimeError(f"The historical source is not fully published at {output}")
            source_contract = dict(contract, nt=2, output=str(output.resolve()))
            if history:
                source_contract.update(harvest_contract=HISTORY_ARGUMENTS[1], history_policy="area_proportional")
                extension = report.get("secondary_extension") or {}
                if extension.get("manifest.json", {}).get("sha256") != request_identity:
                    raise RuntimeError(f"The recorded historical harvest inputs differ at {output}")
            self.verify_baseline_report(report, output, source_contract, self.historical_commit, check_inputs=True)
            if report.get("source_config") != self.source_config:
                raise RuntimeError(f"The recorded ordered members differ at {output}")
            self.record["completed"].append(label)
        self.record["phase"] = "historical"

    def baseline(self, label, output, expected, runner, jobs, contract, arguments):
        check_inputs = runner == BASE_RUNNER
        report = read(output / "report.json")
        if output.exists():
            if not report:
                report = read(output / "status.json")
            self.verify_baseline_report(report, output, contract, self.commit, check_inputs)
            if report.get("status") != expected:
                self.run(label, "resume_history_consistent_baseline.py", "--output", output, "--jobs", jobs)
        else:
            self.run(label, runner, "--output", output, "--jobs", jobs, *arguments)
        published = read(output / "report.json")
        self.verify_baseline_report(published, output, contract, self.commit, check_inputs)
        if published.get("status") != expected or not (output / "final_state.nc").is_file():
            raise RuntimeError(f"Incomplete published model arm: {output}")

    def parallel_baselines(self, phase, cases, parallel):
        self.record["phase"] = phase
        self.save()
        jobs = max(1, self.workers // parallel)
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            tasks = [pool.submit(self.baseline, label, path, expected, runner, jobs, contract, args)
                     for label, path, expected, runner, contract, args in cases]
            for task in as_completed(tasks):
                task.result()

    def historical_cases(self):
        spinup = RESULTS / "spinup"
        spinups = []
        for arm, mode in SPINUP_ARMS.items():
            load = MAINTENANCE_HISTORIES.get(arm, self.default_maintenance)
            config = dict(phase="spinup", age_production=mode, emissions_driven=False, wood_maintenance_load=load)
            arguments = ("--phase", "spinup", "--inputs", INPUTS, "--age-production", mode,
                         "--batch-size", "3", "--wood-maintenance-load", load)
            spinups.append((f"spinup_{arm}", spinup / arm, "passed_dynamic_spinup", BASE_RUNNER, config, arguments))
        histories = []
        for atmosphere in ATMOSPHERES:
            emissions = atmosphere == "emissions"
            for arm, mode in (SPINUP_ARMS if emissions else ARMS).items():
                load = MAINTENANCE_HISTORIES.get(arm, self.default_maintenance)
                parent = spinup / arm
                if self.historical_commit is not None:
                    parent = parent.resolve()
                config = dict(phase="history", age_production=mode, emissions_driven=emissions,
                              wood_maintenance_load=load, spinup_directory=str(parent))
                arguments = ("--inputs", INPUTS, "--spinup-directory", parent, "--age-production", mode,
                             "--wood-maintenance-load", load, "--batch-size", "5", *HISTORY_ARGUMENTS)
                if emissions:
                    arguments += ("--emissions-driven",)
                histories.append((f"history_{atmosphere}_{arm}", RESULTS / f"historical_{atmosphere}" / arm,
                                  "passed_historical", BASE_RUNNER, config, arguments))
        return spinups, histories

    def run_matrix(self, spinups, histories):
        if self.historical_commit is None:
            self.parallel_baselines("spinup", spinups, min(len(spinups), self.workers))
            if self.through == "spinup":
                return
            self.parallel_baselines("historical", histories, min(len(histories), self.workers))
        h1 = RESULTS / "historical_emissions/H1"
        h1_identity = read(h1 / "report.json")["run_identity"]
        evaluation = RESULTS / "evaluation_2020"
        summary = read(evaluation / "summary.json")
        if (summary.get("status") != "complete_cohort_age_2020_evaluation"
                or summary.get("model_run_identity") != h1_identity):
            self.run("evaluation_2020", "evaluate_cohort_age_2020.py",
                     "--checkpoint", h1 / "checkpoints/state_2020.nc", "--output", evaluation)
        if self.through == "history":
            return

        self.record["phase"] = "idealized"
        self.save()
        idealized = RESULTS / "stand_experiments/manifest.json"
        local = read(idealized)
        if local.get("status") == "complete":
            if (local.get("schema") != "natural-wood-v2-local-mechanism"
                    or local.get("history_run_identity") != h1_identity or local.get("configuration_count") != 7):
                raise ValueError(f"The completed local experiment uses another model or donor: {idealized}")
        else:
            self.run("local", LOCAL_RUNNER, "--jobs", min(25, self.workers))
        local_analysis = idealized.parent / "analysis"
        if read(local_analysis / "summary.json").get("status") != "complete":
            self.run("local_statistics", "analyze_idealized_age_mechanism.py",
                     "--source-dir", idealized.parent, "--output", local_analysis)
        if self.through == "idealized":
            return

        futures = []
        future_batch_size = 10
        for scenario in SCENARIOS:
            for atmosphere in ATMOSPHERES:
                for arm, mode in ARMS.items():
                    parent = RESULTS / f"historical_{atmosphere}" / arm
                    history = read(parent / "report.json")
                    detail = atmosphere == "emissions" and (arm == "H1" or scenario in ("VL", "LN"))
                    config = dict(arm=arm, age_production=mode, atmosphere=atmosphere, scenario=scenario,
                                  end_year=2099, detailed_age=detail, wood_maintenance_load=self.default_maintenance,
                                  history_run_identity=history["run_identity"],
                                  arithmetic_join="exact" if self.exact_arithmetic_alignment else None)
                    arguments = ("--scenario", scenario, "--atmosphere", atmosphere, "--arm", arm,
                                 "--batch-size", str(future_batch_size))
                    if detail:
                        arguments += ("--detailed-age",)
                    if self.exact_arithmetic_alignment:
                        arguments += ("--exact-arithmetic-alignment",)
                    futures.append((f"future_{atmosphere}_{scenario}_{arm}",
                                    RESULTS / f"future_{atmosphere}" / scenario / arm,
                                    "passed_future", FUTURE_RUNNER, config, arguments))
        # Start the arms that retain detailed age diagnostics first.
        futures.sort(key=lambda case: not case[4]["detailed_age"])
        batches_per_arm = (len(self.source_config) + future_batch_size - 1) // future_batch_size
        parallel = min(len(futures), max(1, self.workers // batches_per_arm))
        self.parallel_baselines("baseline_futures", futures, parallel)

        self.record["phase"] = "dependent_experiments"
        self.save()
        self.run("prepare_sources", "prepare_own_history_sources.py")
        analysis = RESULTS / "own_history_analysis"
        if not (analysis / "summary.json").is_file():
            self.run("baseline_statistics", "analyze_history_consistent_age_response.py", "--output", analysis)
        self.run("prepare_birth", BIRTH_RUNNER, "--prepare")
        self.run("prepare_retention", RETENTION_RUNNER, "--prepare")
        self.run("prepare_p1", P1_RUNNER, "--prepare")

        # The protection workers spend longer per batch on land event previews.
        # Match the three concurrent branches to their measured CPU workloads.
        p1_jobs = max(1, min(50, self.workers * 3 // 40))
        birth_jobs = max(1, self.workers * 15 // 40)
        retention_jobs = self.workers - birth_jobs - p1_jobs
        self.record["dependent_job_limits"] = dict(
            birth_and_sensitivity=birth_jobs, retention=retention_jobs, p1=p1_jobs)
        self.save()

        def birth_and_sensitivity():
            self.run_if_incomplete("birth", BIRTH_RUNNER, "birth_source_age_response", birth_jobs,
                                   "--run", "--resume")
            self.run("prepare_sensitivity", BIRTH_RUNNER, "--prepare", "--maintenance-sensitivity")
            self.run_if_incomplete("sensitivity", BIRTH_RUNNER, "wood_maintenance_sensitivity", birth_jobs,
                                   "--run", "--resume", "--maintenance-sensitivity")

        def management():
            self.run_if_incomplete("retention", RETENTION_RUNNER, "land_supply_limited_young_retention", retention_jobs,
                                   "--run", "--resume")
            analysis = RESULTS / "land_supply_limited_young_retention/analysis/summary.json"
            if read(analysis).get("status") != "complete":
                self.run("retention_statistics", "analyze_land_supply_limited_young_retention.py")

        def p1():
            self.run_if_incomplete("p1", P1_RUNNER, "p1_source_age_redistribution", p1_jobs, "--run")

        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(work) for work in (birth_and_sensitivity, management, p1)]
            for task in as_completed(tasks):
                task.result()

    def run_if_incomplete(self, label, runner, folder, jobs, *arguments):
        directory = RESULTS / folder
        manifest = directory / "execution_manifest.json"
        if read(manifest).get("status") != "complete":
            self.run(label, runner, "--jobs", jobs, *arguments)
        published = read(manifest)
        if (published.get("status") != "complete"
                or published.get("plan_identity") != read(directory / "PLAN.json")["plan_identity"]):
            raise RuntimeError(f"Incomplete or mismatched experiment family: {manifest}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=min(320, len(os.sched_getaffinity(0))))
    cli.add_argument("--through", choices=("spinup", "history", "idealized", "matrix"), default="matrix")
    cli.add_argument("--exact-arithmetic-alignment", action="store_true",
                     help="Use xarray exact arithmetic joins in the twenty baseline futures")
    cli.add_argument("--historical-code-commit",
                     help="Require fully published PI and historical arms from this matrix revision")
    args = cli.parse_args()
    if args.historical_code_commit is not None and args.through == "spinup":
        cli.error("--historical-code-commit continues from completed history")
    if args.workers < 4 or args.workers > len(os.sched_getaffinity(0)):
        cli.error("Use at least four workers and at most the assigned logical CPUs")
    MONITOR.mkdir(parents=True, exist_ok=True)
    (MONITOR / "logs").mkdir(exist_ok=True)
    with (MONITOR / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        matrix = Matrix(args.workers, args.through, args.exact_arithmetic_alignment, args.historical_code_commit)
        matrix.check_previous_processes()
        spinups, histories = matrix.historical_cases()
        if matrix.historical_commit is not None:
            matrix.accept_published_history(spinups + histories)
        matrix.save()
        try:
            matrix.run_matrix(spinups, histories)
            matrix.record.update(status="complete" if args.through == "matrix" else "stage_complete",
                                 completed_at_utc=now())
        except BaseException as error:
            matrix.record.update(status="failed", error=f"{type(error).__name__}: {error}", failed_at_utc=now())
            raise
        finally:
            matrix.save()


if __name__ == "__main__":
    main()
