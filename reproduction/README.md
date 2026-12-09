# Model integrations and extraction

Run commands from the root of the Git checkout on Linux. The model environment was recorded with CPython 3.10.12. The figure commands use the separate environment in the [repository README](../README.md).

## Check the distribution

```bash
python3.10 -m venv .venv-model
.venv-model/bin/python -m pip install -r environment/requirements-lock.txt
sha256sum --quiet -c reproduction/SHA256SUMS
.venv-model/bin/python scripts/validate_source_data.py
.venv-model/bin/python -m pytest -q tests
```

The checksum inventory covers the prepared inputs, joint parameter file, observation tables, member-level source data and spatial masks. The validation command checks member identifiers against their original positions in every paired table.

## Simulate the baseline and factorial experiments

```bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
workers=8
.venv-model/bin/python -B workflows/run_cohort_experiment_matrix.py --workers "$workers" --through matrix --exact-arithmetic-alignment
.venv-model/bin/python -B workflows/audit_cohort_experiment_matrix.py > outputs/age_module/verification/audit.json
```

Choose a worker count from four to the number of logical CPUs allocated to the process. The baseline and factorial matrix used about 531 GiB of disk space. The additional management integrations require further storage. The driver writes progress to `outputs/age_module/verification/status.json`. Completed runs retain their member order, parameter sets, parent identities and checks on area and carbon accounting.

| Stage | Experimental design |
|---|---|
| Initialization and history | Five 2,000-year dynamic initializations end at 850. Seven historical integrations reach 2022. Five use emissions and two prescribe concentrations. The historical workers load the arithmetic kernels used for this stage from `oscar/_core/_model/_modules/historical/`. |
| Benchmarks | The default emissions-driven H1 state in 2020 is compared with GAMI forest age and FRA forest area and living carbon. |
| Stand development | Seven one-hectare conditions use the matched H1 pasture donor. The conditions vary establishment schedule, age-dependent production and wood maintenance. |
| Baseline futures | Twenty integrations cross five pathways, two atmospheric modes and the H0/H1 production contrast. Each uses its own historical end state. |
| Factorial futures | Twenty-two integrations cover four birth-source treatments, ten Cancel treatments, two Shift treatments and six wood-maintenance settings in VL and LN. |

The default wood-maintenance load is 0.32. The sensitivity settings are 0, 0.15 and 0.50. Unaged primary forest has a production multiplier of one. Historical and future workers use two native half-steps per year. Net land uptake is `D_Fland − D_Eluc`. Each member and arm uses its own 2013–2022 mean temperature aligned to 1.15 °C. Peak warming uses 2022–2099 annual means (latest tie in five-pathway summaries, earliest tie in management summaries); peak-window and censoring conventions for individual tables are recorded in the [extraction inventory](../source_data/reproduction.json).

## Complete the four-threshold management experiments

```bash
.venv-model/bin/python -B management/run_thresholds.py --prepare
.venv-model/bin/python -B management/run_thresholds.py --jobs "$workers"
.venv-model/bin/python -B management/analyze_thresholds.py --workers "$workers"
```

Use 1–250 workers for the supplementary management runs. The threshold runner uses the completed baseline and factorial runs. It adds the six avoided-clearing (`Cancel`) cases for H0 at 10, 20 and 30 years and six displaced-clearing (`Shift`) cases for H1 at 20, 30 and 40 years. Together the experiments cover 24 managed configurations, including the 12 in the factorial matrix. `Cancel` (avoided clearing) withdraws operations below each threshold. `Shift` (displaced clearing) moves requests to eligible stands and records delivered and unmet service. The 30- and 40-year `Shift` rules apply a bounded roundoff correction to temporary available area.

The analysis writes to `outputs/age_module/management_thresholds/analysis/`. Each pathway, rule, production setting and threshold is paired against its own unmanaged baseline. The output includes 12,000 paired member rows and 4,000 member-level H1–H0 Cancel interactions. The two member tables use gzip compression.

## Extract source tables and redraw from the integrations

```bash
.venv-model/bin/python -B scripts/rebuild_source_data.py --out-dir outputs/figure_tables
.venv-figures/bin/python reproduce.py --source-data outputs/figure_tables \
    --management-data outputs/age_module/management_thresholds/analysis --out outputs/rebuilt_figures
```

The extractor reads the completed matrix, checks its audit, input manifest and paired plan, then builds the source tables in a new directory. Five observational tables and the map geometry are carried through at their recorded digests. `scripts/rebuild_source_data_remote.py` runs the same extraction over SSH. Supply `--ssh-target`, `--server-study` (the absolute path of the simulation checkout) and a new local `--out-dir`. Use `--remote-python` for an interpreter outside the default `.venv-model/bin/python`.

## Depletion sensitivity

The structural comparison retains or resets the age of secondary forest only when standing harvest exhausts the available cohort. Five member–period cases use the historical and future states from the completed matrix. The historical case supplies the corresponding VL continuation for member 5660.

```bash
runs=outputs/depletion
mkdir -p "$runs"
while read -r stage member pos; do
  for arm in H0 H1; do
    for rule in retain reset; do
      inherited=()
      if [[ "$stage" == VL && "$member" == 5660 ]]; then
        inherited=(--inherited "$runs/historical-5660-$arm-$rule/final_state.nc")
      fi
      .venv-model/bin/python -B sensitivity/run_depletion.py "$stage" "$arm" "$rule" "$member" "$pos" \
          "$runs/$stage-$member-$arm-$rule" "${inherited[@]}"
    done
  done
done <<'CASES'
historical 5660 284
VL 5660 284
VL 180 9
HL 5972 311
HL 6709 350
CASES
.venv-model/bin/python -B sensitivity/summarize_depletion.py "$runs" outputs/age_module "$runs/summary"
```
